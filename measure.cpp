// Large-box physical TST measurement with the frozen adopted NN.
#include "methods.h"
#include "network.h"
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


#include <atomic>
#include <thread>
#include <mutex>
#include <cstdlib>

namespace fs = std::filesystem;
namespace {
// ------------------------- User-adjustable settings -------------------------
constexpr long long N_THERM = 5000;
constexpr double HMC_EVOLUTION_TIME = 1.0;
constexpr int HMC_ITERATIONS_BETWEEN_MEASUREMENTS = 100;
constexpr int CHECKPOINT_EVERY = 100;
constexpr double MD_DT_OVER_DX = 1.0/8.0;
constexpr double BIAS_FLOOR = 1.212270571857839e-5;
constexpr double GD_DT = 0.01;
constexpr double GD_RHO_MINIMUM_THRESHOLD = 0.3;
constexpr int GD_MAX_STEPS = 100000;
constexpr std::array<double,3> REFERENCE_DISPLACEMENTS{0.06,0.04,0.02};
constexpr double REFERENCE_TEMPERATURE = 0.1;
constexpr int PROBES = 16, NEPS = 3;
// Match the validated sampler's small-step, bias-only acceptance convention.
constexpr bool INCLUDE_MD_ENERGY_IN_ACCEPTANCE = false;
const char* MODEL_PATH = "weights/model.txt";
const char* BANK_PATH = "initials/bank.bin";
const char* FORMAT = "AHM_TST_RATE_V1";
std::atomic<bool> stop_requested{false};
static_assert(std::atomic<bool>::is_always_lock_free,"Signal handler requires a lock-free flag");
void request_stop(int) { stop_requested.store(true); }

struct Options {
    std::string out,model=MODEL_PATH,config,contract;
    std::uint64_t seed=0;
    long long warmup=N_THERM,cycles=0,measurements=0;
    int chains=0,threads=1,stride=HMC_ITERATIONS_BETWEEN_MEASUREMENTS;
    int checkpoint_every=CHECKPOINT_EVERY,md_min=0,md_max=0;
    double eta=BIAS_FLOOR,max_seconds=0;
    std::array<double,NEPS> eps{};
    GDSettings gd{GD_DT,GD_RHO_MINIMUM_THRESHOLD,GD_MAX_STEPS};
    bool resume=false;
};
struct Bank {
    std::uint64_t ordinary=0,high=0;
    double temperature=0;
    std::vector<std::vector<double>> fields;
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

// One thread owns one chain, its RNG, checkpoint and measurement files.
bool run_chain(const Options& o,const Bank& bank,std::uint64_t bank_index,
               const CrossingNetwork& model,const std::chrono::steady_clock::time_point started) {
        const fs::path out=o.out;
        if (!o.resume && fs::exists(out) && !fs::is_empty(out)) throw std::runtime_error("Output is not empty");
        fs::create_directories(out);
        if (model.sites()!=N_x || model.length()!=SIZE) throw std::runtime_error("NN geometry mismatch");
        Evolve state(o.seed);
        Commit c;
        if (o.resume) c=restore(state,o);
        else {
            const auto& field=bank.fields.at(bank_index);
            for (int j=0;j<N_x;++j) {
                state.vars_p[0][j]={field[3*j],field[3*j+1]};
                state.vars_A[0][j]=field[3*j+2];
            }
            state.require_finite();
        }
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
        std::uniform_int_distribution<int> duration_steps(o.md_min,o.md_max);
        std::uniform_real_distribution<double> uniform(0.,1.);
        commit("running");
        while (c.cycle<o.warmup+o.cycles) {
            const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
            if (stop_requested.load() || (o.max_seconds>0 && elapsed>=o.max_seconds)) { stop_requested.store(true); break; }
            state.refresh_momenta();
            const int steps=duration_steps(state.rng);
            const BasicObjects saved=state;
            const double before=state.energy();
            state.evolve_steps(steps);
            const double trial=state.energy(),delta=(trial-before)/TEMP,gauss=state.gauss_max();
            const auto candidate=bias(model,state,o.eta);
            // Agreed small-step HMC convention: accept by frozen NN bias only.
            // Record physical integration error in the chronological history.
            const double loga=candidate.first-current.first-(INCLUDE_MD_ENERGY_IN_ACCEPTANCE?delta:0.0);
            if (!std::isfinite(trial) || !std::isfinite(delta) || !std::isfinite(loga) || !std::isfinite(gauss))
                throw std::runtime_error("Nonfinite HMC proposal");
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
            if (c.cycle%o.checkpoint_every==0 ||
                (c.cycle>o.warmup && (c.cycle-o.warmup)%o.stride==0)) commit("running");
        }
        const bool complete=c.cycle==o.warmup+o.cycles;
        commit(complete?"complete":"interrupted");
        return complete;
}

// Coordinator and run-file helpers follow.
template<class T> T read_binary(std::istream& in) {
    T value{};in.read(reinterpret_cast<char*>(&value),sizeof(value));
    if (!in) throw std::runtime_error("Truncated initial bank");
    return value;
}

Bank read_bank() {
    std::ifstream in(BANK_PATH,std::ios::binary);char magic[8];in.read(magic,8);
    if (!in || std::string(magic,8)!="AHMINI01") throw std::runtime_error("Invalid initial bank");
    const auto nx=read_binary<std::uint64_t>(in);Bank bank;
    bank.ordinary=read_binary<std::uint64_t>(in);bank.high=read_binary<std::uint64_t>(in);
    const double length=read_binary<double>(in);bank.temperature=read_binary<double>(in);
    const double g2=read_binary<double>(in);
    if (nx!=static_cast<unsigned>(N_x) || length!=SIZE || g2!=G2 ||
        bank.temperature!=REFERENCE_TEMPERATURE || !bank.ordinary || !bank.high ||
        bank.ordinary>100000 || bank.high>100000)
        throw std::runtime_error("Initial bank geometry/reference temperature mismatch");
    // These are starting coordinates, not equilibrium draws at the requested T.
    // TEMP may differ from the bank temperature; warm-up uses the requested T.
    bank.fields.resize(bank.ordinary+bank.high,std::vector<double>(3*N_x));
    for (auto& field:bank.fields) for (double& value:field) {
        value=read_binary<double>(in);
        if (!std::isfinite(value)) throw std::runtime_error("Nonfinite initial field");
    }
    if (in.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("Extra bank content");
    return bank;
}

std::uint64_t bank_entry(const Options& o,const Bank& bank,int index) {
    const bool high=index%2;
    const auto count=high?bank.high:bank.ordinary;
    const auto offset=splitmix(o.seed^(high?0x790a2d6ba132ef01ULL:0x84d16ba93c781e52ULL))%count;
    return (high?bank.ordinary:0)+(offset+index/2)%count;
}

std::uint64_t integer(const std::string& s) {
    if (s.empty() || s.find_first_not_of("0123456789")!=std::string::npos)
        throw std::invalid_argument("Expected an unsigned integer");
    return std::stoull(s);
}
int positive_int(const std::string& s) {
    const auto n=integer(s);
    if (!n || n>static_cast<unsigned>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Positive integer outside supported range");
    return static_cast<int>(n);
}
double real(const std::string& s) {
    std::size_t used=0;double v=std::stod(s,&used);
    if (used!=s.size() || !std::isfinite(v)) throw std::invalid_argument("Invalid real argument");
    return v;
}
std::uint64_t random_seed() {
    std::random_device entropy;std::uniform_int_distribution<std::uint64_t> bits;
    return splitmix(bits(entropy)^static_cast<std::uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count()));
}
std::string hex(std::uint64_t x) {
    std::ostringstream s;s<<std::hex<<std::setfill('0')<<std::setw(16)<<x;return s.str();
}
std::string native_configuration(const Options& o) {
    std::ostringstream s;s<<std::setprecision(17)<<FORMAT<<' '<<TEMP<<' '<<SIZE<<' '<<N_x<<' '<<G2<<' '<<DT
        <<' '<<o.warmup<<' '<<o.cycles<<' '<<o.stride<<' '<<o.eta<<' '<<o.md_min<<' '<<o.md_max
        <<' '<<o.gd.dt<<' '<<o.gd.rho_minimum<<' '<<o.gd.max_steps<<' '<<o.checkpoint_every;
    for (double e:o.eps) s<<' '<<e;
    s<<' '<<o.chains<<' '<<o.measurements<<' '<<o.seed<<'\n';return s.str();
}
void read_configuration(Options& o) {
    std::ifstream in(o.config);std::string version,extra;
    in>>version>>TEMP>>SIZE>>N_x>>G2>>DT>>o.warmup>>o.cycles>>o.stride>>o.eta>>o.md_min>>o.md_max
      >>o.gd.dt>>o.gd.rho_minimum>>o.gd.max_steps>>o.checkpoint_every;
    for (double& e:o.eps) in>>e;
    in>>o.chains>>o.measurements>>o.seed;
    if (!in || version!=FORMAT || (in>>extra)) throw std::runtime_error("Invalid run configuration");
    DX=SIZE/N_x;
}
void write_text(const fs::path& path,const std::string& text) {
    std::ofstream out(path.string()+".tmp");out<<text;out.close();
    if (!out) throw std::runtime_error("Cannot write "+path.string());
    fs::rename(path.string()+".tmp",path);
}

// The contract binds checkpoints to exact sources, executable, initial bank,
// model, temperature and run settings. Thread count may change on restart.
std::string contract(const Options& o,const fs::path& executable) {
    std::string value=native_configuration(o)+hex(fingerprint(o.model))+hex(fingerprint(BANK_PATH))
        +hex(fingerprint(executable));
    for (const char* name:{"measure.cpp","methods.cpp","methods.h","network.cpp","network.h"})
        value+=hex(fingerprint(name));
    std::uint64_t h=14695981039346656037ULL;
    for (unsigned char c:value) {h^=c;h*=1099511628211ULL;}
    return hex(h);
}

Options arguments(int argc,char** argv) {
    Options o;
    if (argc>=3 && std::string(argv[1])=="--resume") {
        if (argc>4) throw std::invalid_argument("Usage: measure.out --resume RUN_DIRECTORY [N_THREADS]");
        o.resume=true;o.out=argv[2];o.config=(fs::path(o.out)/"native.conf").string();
        read_configuration(o);o.threads=argc==4?positive_int(argv[3]):1;
    } else {
        if (argc<8 || argc>10) throw std::invalid_argument(
            "Usage: measure.out N_ENS M N_THREADS TEMP N_x SIZE G2 [SEED|auto [OUT_DIRECTORY]]\n"
            "M counts measurements per chain AFTER warm-up; fixed model geometry is 1024 sites, L=50, G2=1.");
        o.chains=positive_int(argv[1]);const auto m=integer(argv[2]);o.threads=positive_int(argv[3]);
        TEMP=real(argv[4]);N_x=positive_int(argv[5]);SIZE=real(argv[6]);G2=real(argv[7]);
        if (TEMP<=0 || SIZE!=50 || N_x!=1024 || G2!=1)
            throw std::invalid_argument("TEMP must be positive; frozen model requires SIZE=50, N_x=1024, G2=1");
        if (!m || o.stride<=0 || N_THERM<0 || m>static_cast<std::uint64_t>((std::numeric_limits<long long>::max()-N_THERM)/o.stride))
            throw std::invalid_argument("Invalid M or iteration count overflow");
        o.measurements=static_cast<long long>(m);o.cycles=o.measurements*o.stride;
        DX=SIZE/N_x;
        const double steps=std::ceil(HMC_EVOLUTION_TIME/(DX*MD_DT_OVER_DX));
        if (!std::isfinite(steps) || steps<1 || steps>std::numeric_limits<int>::max()/2)
            throw std::invalid_argument("Invalid MD duration/timestep");
        const int ref=static_cast<int>(steps);DT=HMC_EVOLUTION_TIME/ref;
        o.md_min=ref/2+1;o.md_max=2*ref-1;
        const double scale=std::sqrt(REFERENCE_TEMPERATURE/TEMP);
        for (int e=0;e<NEPS;++e) o.eps[e]=REFERENCE_DISPLACEMENTS[e]*scale;
        o.seed=argc>8 && std::string(argv[8])!="auto"?integer(argv[8]):random_seed();
        const fs::path root=argc>9?argv[9]:"Out";fs::create_directories(root);
        do {o.out=(root/("run_"+hex(random_seed()))).string();} while (!fs::create_directory(o.out));
        o.config=(fs::path(o.out)/"native.conf").string();
    }
    if (TEMP<=0 || !std::isfinite(TEMP) || SIZE!=50 || N_x!=1024 || G2!=1)
        throw std::invalid_argument("TEMP must be positive; frozen model requires SIZE=50, N_x=1024, G2=1");
    if (o.warmup<0 || o.cycles<=0 || o.stride<=0 || o.cycles%o.stride ||
        o.cycles>std::numeric_limits<long long>::max()-o.warmup || o.cycles/o.stride!=o.measurements ||
        o.chains<=0 || o.checkpoint_every<=0 || o.md_min<=0 || o.md_max<o.md_min ||
        o.eta<=0 || !std::isfinite(o.eta) || DT<=0 || !std::isfinite(DT))
        throw std::invalid_argument("Invalid run settings");
    if (!(o.eps[0]>o.eps[1] && o.eps[1]>o.eps[2] && o.eps[2]>0 && std::isfinite(o.eps[0])))
        throw std::invalid_argument("Invalid displacements");
    if (o.seed>std::numeric_limits<std::uint64_t>::max()-static_cast<unsigned>(o.chains))
        throw std::invalid_argument("Seed range overflow");
    if (const char* value=std::getenv("RATE_MAX_SECONDS")) {
        o.max_seconds=real(value);
        if (o.max_seconds<0) throw std::invalid_argument("Negative time limit");
    }
    o.threads=std::min(o.threads,o.chains);return o;
}

void save_plan(const Options& o,const Bank& bank) {
    std::ostringstream j;j<<std::setprecision(17);
    j<<"{\n  \"format\":\"AHM_LARGE_RATE_V1\",\n  \"contract\":\""<<o.contract
     <<"\",\n  \"byteorder\":\"little\",\n  \"readout\":\"gauge_covariant_v1\",\n"
     <<"  \"model_fnv64\":\""<<hex(fingerprint(o.model))<<"\",\n"
     <<"  \"bank_fnv64\":\""<<hex(fingerprint(BANK_PATH))<<"\",\n"
     <<"  \"acceptance\":\""<<(INCLUDE_MD_ENERGY_IN_ACCEPTANCE?"full Hamiltonian and NN bias":"NN bias only; physical MD error monitored")<<"\",\n"
     <<"  \"parameters\":{\"T\":"<<TEMP<<",\"L\":"<<SIZE<<",\"Nx\":"<<N_x<<",\"g2\":"<<G2
     <<",\"chains\":"<<o.chains<<",\"M\":"<<o.measurements<<",\"warmup\":"<<o.warmup<<",\"cycles\":"<<o.cycles
     <<",\"stride\":"<<o.stride<<",\"eta\":"<<o.eta<<",\"dt\":"<<DT<<",\"md_min\":"<<o.md_min<<",\"md_max\":"<<o.md_max
     <<",\"gd_step\":"<<o.gd.dt<<",\"gd_depth\":"<<o.gd.rho_minimum<<",\"gd_max_steps\":"<<o.gd.max_steps
     <<",\"checkpoint_every\":"<<o.checkpoint_every<<",\"seed\":"<<o.seed<<"},\n  \"probe_count\":16,\n  \"epsilons\":[";
    for (int e=0;e<NEPS;++e) j<<(e?",":"")<<o.eps[e];
    j<<"],\n  \"chain_seeds\":[";
    for (int i=0;i<o.chains;++i) j<<(i?",":"")<<splitmix(o.seed+static_cast<unsigned>(i));
    j<<"],\n  \"initial_bank_indices\":[";
    for (int i=0;i<o.chains;++i) j<<(i?",":"")<<bank_entry(o,bank,i);
    j<<"],\n  \"initial_groups\":[";
    for (int i=0;i<o.chains;++i) j<<(i?",":"")<<'"'<<(i%2?"high":"ordinary")<<'"';
    j<<"],\n  \"source_fnv64\":{\n";bool comma=false;
    for (const char* name:{"measure.cpp","methods.cpp","methods.h","network.cpp","network.h"}) {
        j<<(comma?",\n":"")<<"    \""<<name<<"\":\""<<hex(fingerprint(name))<<'"';comma=true;
    }
    j<<"\n  }\n}\n";write_text(fs::path(o.out)/"plan.json",j.str());
}

struct RunLock {
    fs::path path;
    explicit RunLock(const fs::path& directory):path(directory/"run.lock") {
        if (!fs::create_directory(path)) throw std::runtime_error("Run is locked; check for a live job before removing a stale run.lock");
    }
    ~RunLock(){std::error_code ignored;fs::remove(path,ignored);}
};
} // namespace

int main(int argc,char** argv) {
    try {
        const std::uint32_t endian=1;
        if (*reinterpret_cast<const unsigned char*>(&endian)!=1 || sizeof(double)!=8 || !std::numeric_limits<double>::is_iec559)
            throw std::runtime_error("Measurement archives require little-endian IEEE754 doubles");
        Options o=arguments(argc,argv);RunLock lock(o.out);
        const CrossingNetwork model(o.model,N_x,SIZE);const Bank bank=read_bank();
        o.contract=contract(o,fs::canonical(argv[0]));
        if (o.resume) {
            if (contents(fs::path(o.out)/"contract.txt")!=o.contract+"\n")
                throw std::runtime_error("Cannot resume: model, bank, sources, executable or configuration changed");
        } else {
            write_text(o.config,native_configuration(o));
            write_text(fs::path(o.out)/"contract.txt",o.contract+"\n");save_plan(o,bank);
        }
        std::signal(SIGINT,request_stop);std::signal(SIGTERM,request_stop);
        const auto started=std::chrono::steady_clock::now();
        std::atomic<int> next{0},completed{0};std::mutex mutex;std::string error;
        auto status=[&](const std::string& state) {
            std::ostringstream text;text<<"status\t"<<state<<"\ncompleted_chains\t"<<completed.load()
                <<"\nrequested_chains\t"<<o.chains<<"\nseconds_this_invocation\t"
                <<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<'\n';
            if (!error.empty()) text<<"error\t"<<error<<'\n';
            write_text(fs::path(o.out)/"status.txt",text.str());
        };
        status("running");
        auto worker=[&]() {
            try {
                while (!stop_requested.load()) {
                    const int i=next.fetch_add(1);if (i>=o.chains) break;
                    Options child=o;child.seed=splitmix(o.seed+static_cast<unsigned>(i));
                    child.out=(fs::path(o.out)/("chain_"+std::to_string(i))).string();
                    // Untouched chains in an interrupted job start normally.
                    child.resume=o.resume && fs::exists(fs::path(child.out)/"commit.txt");
                    if (o.resume && !child.resume && fs::exists(child.out)) {
                        // A crash before the first atomic commit has no accepted records.
                        // Refuse ambiguous remnants instead of deleting arbitrary files.
                        if (!fs::is_empty(child.out)) throw std::runtime_error("Uncommitted chain directory: inspect "+child.out);
                    }
                    if (!run_chain(child,bank,bank_entry(o,bank,i),model,started)) break;
                    ++completed;std::lock_guard<std::mutex> guard(mutex);status("running");
                }
            } catch (const std::exception& e) {
                stop_requested.store(true);std::lock_guard<std::mutex> guard(mutex);if (error.empty()) error=e.what();
            }
        };
        std::vector<std::thread> threads;
        try {for (int i=0;i<o.threads;++i) threads.emplace_back(worker);}
        catch(const std::exception& e){stop_requested.store(true);std::lock_guard<std::mutex> guard(mutex);error=e.what();}
        for (auto& thread:threads) thread.join();
        status(!error.empty()?"failed":completed==o.chains?"complete":"interrupted");
        if (!error.empty()) throw std::runtime_error(error);
        return completed==o.chains?0:75;
    } catch (const std::exception& e) {std::cerr<<"Measurement failed: "<<e.what()<<'\n';return 1;}
}
