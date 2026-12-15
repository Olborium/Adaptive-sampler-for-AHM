#!/bin/bash
set -e
cd "$(dirname "$0")"
# Compile once on the cluster before launching parallel jobs.
c++ -std=c++17 -O3 -pthread measure.cpp methods.cpp network.cpp -o measure.out
