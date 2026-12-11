// One independent, frozen-NN HMC chain and finite-displacement probes.
#include "methods.h"
#include "../network.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
volatile std::sig_atomic_t stop_requested = 0;
void request_stop(int) { stop_requested = 1; }
constexpr int PROBES = 16, NEPS = 3;
const char *FORMAT = "AHM_TST_RATE_V1";

struct Options {
    std::string out, model, config, contract;
    std::uint64_t seed = 0;
    long long warmup, cycles;
    int stride, checkpoint_every, md_min, md_max, short_min, short_max;
    double eta, short_probability, max_seconds = 0;
    std::array<double, NEPS> eps;
    GDSettings gd;
    bool resume = false;
};

std::uint64_t splitmix(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::string contents(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path.string());
    return std::string(std::istreambuf_iterator<char>(in), {});
}

// Checkpoint corruption check; the Python launch contract separately uses SHA256.
std::uint64_t fingerprint(const fs::path &path) {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : contents(path)) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

Options options(int argc, char **argv) {
    Options o;
    bool have_seed = false;
    for (int i=1; i<argc; ++i) {
        std::string key=argv[i];
        if (key=="--resume") { o.resume=true; continue; }
        if (++i==argc) throw std::runtime_error("Missing argument for " + key);
        std::string value=argv[i];
        if (key=="--out") o.out=value;
        else if (key=="--model") o.model=value;
        else if (key=="--config") o.config=value;
        else if (key=="--contract") o.contract=value;
        else if (key=="--seed") { o.seed=std::stoull(value); have_seed=true; }
        else if (key=="--max-seconds") o.max_seconds=std::stod(value);
        else throw std::runtime_error("Unknown argument: " + key);
    }
    if (o.out.empty() || o.model.empty() || o.config.empty() || o.contract.empty() || !have_seed)
        throw std::runtime_error("Use run.sh / run.py to supply a complete measurement plan");
    std::ifstream in(o.config);
    std::string version, extra;
    in >> version >> TEMP >> SIZE >> N_x >> G2 >> DT
       >> o.warmup >> o.cycles >> o.stride >> o.eta
       >> o.md_min >> o.md_max >> o.short_probability >> o.short_min >> o.short_max
       >> o.gd.dt >> o.gd.rho_minimum >> o.gd.max_steps >> o.checkpoint_every;
    for (double &e : o.eps) in >> e;
    if (!in || version!=FORMAT || (in >> extra)) throw std::runtime_error("Bad native configuration");
    for (double v : {TEMP,SIZE,G2,DT,o.eta,o.gd.dt,o.gd.rho_minimum})
        if (!std::isfinite(v) || v<=0) throw std::runtime_error("Nonpositive/nonfinite physical parameter");
    if (N_x<4 || o.warmup<0 || o.cycles<=0 || o.stride<=0 || o.cycles%o.stride ||
        o.cycles>std::numeric_limits<long long>::max()-o.warmup ||
        o.md_min<=0 || o.md_max<o.md_min || o.short_min<=0 || o.short_max<o.short_min ||
        !std::isfinite(o.short_probability) || o.short_probability<0 || o.short_probability>1 ||
        o.gd.rho_minimum>=1 || o.gd.max_steps<=0 || o.checkpoint_every<=0 ||
        !std::isfinite(o.max_seconds) || o.max_seconds<0)
        throw std::runtime_error("Invalid measurement parameters");
    for (double e : o.eps) if (!std::isfinite(e) || e<=0) throw std::runtime_error("Invalid displacement");
    if (!(o.eps[0]>o.eps[1] && o.eps[1]>o.eps[2])) throw std::runtime_error("Displacements must decrease strictly");
    DX=SIZE/N_x;
    return o;
}

struct Commit {
    long long cycle=0, records=0;
    std::array<std::uintmax_t,4> bytes{};
    std::string checkpoint;
    std::uint64_t checksum=0;
};
const std::array<std::string,4> OUTPUTS = {"history.csv","measurements.csv","coordinates.f64","probes.i32"};

void save_state(const Evolve &s, const Options &o, const Commit &c, const fs::path &path) {
    std::ofstream out(path);
    out << std::setprecision(17) << FORMAT << ' ' << std::quoted(o.contract) << ' '
        << c.cycle << ' ' << c.records << ' ' << o.seed << ' ' << N_x << '\n'
        << std::quoted(contents(o.config)) << '\n' << fingerprint(o.model) << '\n' << s.rng << '\n';
    for (int j=0;j<N_x;++j)
        out << s.vars_p[0][j].real() << ' ' << s.vars_p[0][j].imag() << ' '
            << s.vars_p[1][j].real() << ' ' << s.vars_p[1][j].imag() << ' '
            << s.vars_A[0][j] << ' ' << s.vars_A[1][j] << '\n';
    out.close();
    if (!out) throw std::runtime_error("Checkpoint write failed");
}

Commit restore(Evolve &s, const Options &o) {
    Commit c;
    std::ifstream commit(fs::path(o.out)/"commit.txt");
    std::string version, contract, extra;
    commit >> version >> contract >> c.cycle >> c.records;
    for (auto &b:c.bytes) commit >> b;
    commit >> c.checkpoint >> c.checksum;
    if (!commit || version!=FORMAT || contract!=o.contract || (commit >> extra) ||
        c.cycle<0 || c.cycle>o.warmup+o.cycles ||
        c.records!=std::max(0LL,c.cycle-o.warmup)/o.stride ||
        c.checkpoint!="checkpoint_"+std::to_string(c.cycle)+".txt")
        throw std::runtime_error("Invalid or incompatible commit pointer");
    const auto path=fs::path(o.out)/c.checkpoint;
    if (fingerprint(path)!=c.checksum) throw std::runtime_error("Checkpoint checksum mismatch");
    std::ifstream in(path);
    long long cycle, records;
    std::uint64_t seed, model_hash;
    int nx;
    std::string config;
    in >> version >> std::quoted(contract) >> cycle >> records >> seed >> nx
       >> std::quoted(config) >> model_hash >> s.rng;
    if (!in || version!=FORMAT || contract!=o.contract || cycle!=c.cycle || records!=c.records ||
        seed!=o.seed || nx!=N_x || config!=contents(o.config) || model_hash!=fingerprint(o.model))
        throw std::runtime_error("Checkpoint contract mismatch");
    for (int j=0;j<N_x;++j) {
        double pr,pi,mr,mi;
        in >> pr >> pi >> mr >> mi >> s.vars_A[0][j] >> s.vars_A[1][j];
        if (!in) throw std::runtime_error("Truncated checkpoint");
        s.vars_p[0][j]=cd(pr,pi);s.vars_p[1][j]=cd(mr,mi);
    }
    if (in >> extra) throw std::runtime_error("Extra checkpoint content");
    s.require_finite();
    if (c.bytes[2]!=std::uintmax_t(c.records)*N_x*3*sizeof(double) ||
        c.bytes[3]!=std::uintmax_t(c.records)*PROBES*NEPS*2*sizeof(std::int32_t))
        throw std::runtime_error("Invalid committed binary sizes");
    for (size_t i=0;i<OUTPUTS.size();++i)
        if (fs::file_size(fs::path(o.out)/OUTPUTS[i])<c.bytes[i])
            throw std::runtime_error("Committed output is truncated");
    // Validate every checkpoint/input before touching any uncommitted tail.
    for (size_t i=0;i<OUTPUTS.size();++i) fs::resize_file(fs::path(o.out)/OUTPUTS[i],c.bytes[i]);
    return c;
}

std::pair<double,double> bias(const CrossingNetwork &model,const Evolve &s,double eta) {
    const double z=model.logit(s,SIZE), log_score=-CrossingNetwork::softplus(-z), log_eta=std::log(eta);
    const double shift=std::max(log_score,log_eta);
    return {shift+std::log(std::exp(log_score-shift)+std::exp(log_eta-shift)),CrossingNetwork::sigmoid(z)};
}

std::pair<double,double> scalar_summary(const BasicObjects &s) {
    double rho2=0,minimum=std::numeric_limits<double>::infinity();
    for (cd phi:s.vars_p[0]) { rho2+=std::norm(phi)/N_x;minimum=std::min(minimum,std::abs(phi)); }
    return {rho2,minimum};
}

void measure(const Evolve &s,const Options &o,const Commit &c,double W,double score,
             std::ofstream &table,std::ofstream &coordinates,std::ofstream &probes) {
    const auto original=gradient_descent(s,o.gd);
    const auto probe_seed=splitmix(o.seed ^ splitmix(std::uint64_t(c.records)+0x49a738dba1ULL));
    std::mt19937_64 generator(probe_seed);
    std::array<long long,NEPS> hits{},absolute{},signed_sum{};
    std::array<int,NEPS> maximum{};
    for (int d=0;d<PROBES;++d) {
        Evolve velocity=s;
        velocity.refresh_momenta(generator);
        for (int e=0;e<NEPS;++e) {
            const auto endpoint=gradient_descent(displaced_coordinates(velocity,o.eps[e]),o.gd);
            const long long jump=static_cast<long long>(endpoint.sector)-original.sector;
            if (jump<std::numeric_limits<std::int32_t>::min() || jump>std::numeric_limits<std::int32_t>::max())
                throw std::runtime_error("Sector jump outside probe format");
            const std::int32_t record[2]={static_cast<std::int32_t>(jump),endpoint.steps};
            probes.write(reinterpret_cast<const char *>(record),sizeof(record));
            hits[e]+=jump!=0;absolute[e]+=std::abs(jump);signed_sum[e]+=jump;
            maximum[e]=std::max(maximum[e],endpoint.steps);
        }
    }
    const auto rho=scalar_summary(s);
    for (int e=0;e<NEPS;++e)
        table << c.records << ',' << c.cycle << ',' << o.eps[e] << ',' << hits[e] << ','
              << absolute[e] << ',' << signed_sum[e] << ',' << W << ',' << score << ','
              << s.energy() << ',' << rho.first << ',' << rho.second << ',' << original.sector << ','
              << original.steps << ',' << maximum[e] << ',' << probe_seed << '\n';
    for (int j=0;j<N_x;++j) {
        const double row[3]={s.vars_p[0][j].real(),s.vars_p[0][j].imag(),s.vars_A[0][j]};
        coordinates.write(reinterpret_cast<const char *>(row),sizeof(row));
    }
}

int main(int argc,char **argv) {
    try {
        const Options o=options(argc,argv);
        std::signal(SIGINT,request_stop);std::signal(SIGTERM,request_stop);
        const fs::path out=o.out;
        if (!o.resume && fs::exists(out) && !fs::is_empty(out)) throw std::runtime_error("Output is not empty");
        fs::create_directories(out);
        CrossingNetwork model(o.model);
        if (model.sites()!=N_x || model.length()!=SIZE) throw std::runtime_error("NN geometry mismatch");
        Evolve state(o.seed);
        Commit c;
        if (o.resume) c=restore(state,o);
        else state.random_coordinates(.05,.05);
        std::array<std::ofstream,4> files;
        for (size_t i=0;i<files.size();++i) {
            files[i].open(out/OUTPUTS[i],std::ios::binary|(o.resume?std::ios::app:std::ios::trunc));
            files[i] << std::setprecision(17);
            if (!files[i]) throw std::runtime_error("Cannot open output");
        }
        if (!o.resume) {
            files[0] << "cycle,accepted,acceptance_probability,md_steps,energy,delta_H_over_T,gauss_trial,rho2,minrho,CS,score,W\n";
            files[1] << "record,cycle,epsilon,K,abs_sum,signed_sum,W,score,energy,rho2,minrho,sector,gd_steps,max_endpoint_steps,probe_seed\n";
        }
        auto commit=[&](const char *status) {
            for (size_t i=0;i<files.size();++i) {
                files[i].flush();
                if (!files[i]) throw std::runtime_error("Output write failed");
                c.bytes[i]=fs::file_size(out/OUTPUTS[i]);
            }
            const std::string previous=c.checkpoint;
            c.checkpoint="checkpoint_"+std::to_string(c.cycle)+".txt";
            save_state(state,o,c,out/(c.checkpoint+".tmp"));
            fs::rename(out/(c.checkpoint+".tmp"),out/c.checkpoint);
            c.checksum=fingerprint(out/c.checkpoint);
            std::ofstream pointer(out/"commit.tmp");
            pointer << FORMAT << ' ' << o.contract << ' ' << c.cycle << ' ' << c.records;
            for (auto b:c.bytes) pointer << ' ' << b;
            pointer << ' ' << c.checkpoint << ' ' << c.checksum << '\n';pointer.close();
            if (!pointer) throw std::runtime_error("Commit pointer write failed");
            fs::rename(out/"commit.tmp",out/"commit.txt");
            if (!previous.empty() && previous!=c.checkpoint) fs::remove(out/previous);
            std::ofstream info(out/"state.tmp");
            info << "{\"status\":\"" << status << "\",\"cycle\":" << c.cycle
                 << ",\"records\":" << c.records << ",\"readout\":\"gauge_covariant_v1\"}\n";
            info.close();fs::rename(out/"state.tmp",out/"state.json");
        };
        auto current=bias(model,state,o.eta);
        std::uniform_int_distribution<int> long_steps(o.md_min,o.md_max),short_steps(o.short_min,o.short_max);
        std::uniform_real_distribution<double> uniform(0.,1.);
        const auto started=std::chrono::steady_clock::now();
        commit("running");
        while (c.cycle<o.warmup+o.cycles) {
            const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
            if (stop_requested || (o.max_seconds>0 && elapsed>=o.max_seconds)) break;
            const int steps=(o.short_probability>0 && uniform(state.rng)<o.short_probability)?short_steps(state.rng):long_steps(state.rng);
            state.refresh_momenta();
            const BasicObjects saved=state;
            const double before=state.energy();
            state.evolve_steps(steps);
            const double trial=state.energy(),delta=(trial-before)/TEMP,gauss=state.gauss_max();
            const auto candidate=bias(model,state,o.eta);
            // Agreed small-step HMC convention: accept by frozen NN bias only.
            // Record physical integration error in the chronological history.
            const double loga=candidate.first-current.first;
            if (!std::isfinite(trial) || !std::isfinite(delta) || !std::isfinite(loga)) throw std::runtime_error("Nonfinite HMC proposal");
            const double probability=std::exp(std::min(0.,loga));
            const bool accepted=uniform(state.rng)<probability;
            if (accepted) current=candidate;
            else { state.vars_p=saved.vars_p;state.vars_A=saved.vars_A; }
            ++c.cycle;
            const auto rho=scalar_summary(state);
            files[0] << c.cycle << ',' << accepted << ',' << probability << ',' << steps << ','
                     << (accepted?trial:before) << ',' << delta << ',' << gauss << ','
                     << rho.first << ',' << rho.second << ',' << state.cs() << ',' << current.second << ',' << current.first << '\n';
            if (c.cycle>o.warmup && (c.cycle-o.warmup)%o.stride==0) {
                measure(state,o,c,current.first,current.second,files[1],files[2],files[3]);
                ++c.records;
            }
            if (c.cycle%o.checkpoint_every==0) commit("running");
        }
        const bool complete=c.cycle==o.warmup+o.cycles;
        commit(complete?"complete":"interrupted");
        std::cout << (complete?"complete":"interrupted") << ": " << c.cycle << " cycles, " << c.records << " measured fields\n";
        return complete?0:75;
    } catch (const std::exception &e) { std::cerr << e.what() << '\n';return 1; }
}
