// include/strata/core/standin_learn.hpp - STRATA_STANDIN_LEARN / STRATA_STANDIN_APPLY (opt-in, with STRATA_ROUTE_RESIDENT).
//
// STRATA_ROUTE_RESIDENT gives a missed expert's place to one in the GPU cache, a stand-in s for the router's pick e.  The
// learner takes every n-th such move, computes both experts on the same input on a CPU thread of its own, and keeps the scale
// c that brings y_s closest to y_e (least squares: c = y_s . y_e / y_s . y_s) for each (layer, e), from 32 samples on; until
// then the layer's.  With _APPLY a stand-in's routing weight is multiplied by e's scale.  Nothing is trained beforehand and
// nothing is stored: every start learns anew.
//
// From sangharshadhyeta/Strata-HotRod (include/strata/core/standin_pool.hpp, 4e0b5d18dd and 7cf5e8d715, MIT): the estimate,
// its decay and its sample count.  Copyright (c) 2026 Niko1221 and the Strata contributors, Copyright (c) 2026 Sangharsh Adhyeta and
// Strata-HotRod contributors.  Host only (tests/core/standin_learn_test.cpp).
#pragma once

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {

class StandinLearner {
public:
    /// The output of an expert on x (n_embd floats each); false: its bytes or its format are not there.
    using Eval = std::function<bool(int64_t layer, int32_t expert, const float* x, float* y)>;
    static constexpr int64_t kReady = 32;     ///< samples a scale needs
    static constexpr double kDecay = 0.98;    ///< a sample

    struct Sums {
        double num = 0.0, den = 0.0, ee = 0.0;   // y_s . y_e, y_s . y_s, y_e . y_e
        int64_t n = 0;
        void add(double sxy, double sxx, double syy) {
            num = kDecay * num + sxy;
            den = kDecay * den + sxx;
            ee = kDecay * ee + syy;
            ++n;
        }
        bool ready() const { return n >= kReady && ee > 0.0; }
        double scale() const { return std::max(0.0, num / std::max(den, 1e-30)); }          // (a weight cannot be negative)
        double miss(double c) const { return std::max(0.0, ee - 2.0 * c * num + c * c * den); }   // |y_e - c y_s|^2
    };

    StandinLearner(int64_t layers, int64_t experts, int64_t n_embd, int every, Eval eval)
        : experts_(experts), n_embd_(n_embd), every_(std::max(every, 1)), eval_(std::move(eval)), layer_((size_t) layers),
          expert_((size_t) (layers * experts)), scale_((size_t) (layers * experts), 1.0f), th_([this] { loop(); }) {}
    ~StandinLearner() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        th_.join();
    }
    StandinLearner(const StandinLearner&) = delete;
    StandinLearner& operator=(const StandinLearner&) = delete;

    /// The rows of `layer` the GPU rang: `was` [n_tok][k] = the expert a stand-in replaced, -1 for a kept pick; `now` = the
    /// picks; `x` [n_tok][n_embd].  Copies what it takes; a full queue drops the sample.
    void moved(int64_t layer, const int32_t* was, const int32_t* now, const float* x, int64_t n_tok, int64_t k) {
        bool any = false;
        for (int64_t i = 0; i < n_tok * k; ++i) {
            const int32_t e = ((const volatile int32_t*) was)[i], s = ((const volatile int32_t*) now)[i];
            if (e < 0 || e >= experts_ || s < 0 || s >= experts_ || moves_++ % every_ != 0) continue;
            std::lock_guard<std::mutex> lk(mu_);
            if (q_.size() >= kQueue) { ++dropped_; continue; }
            const float* row = x + i / k * n_embd_;
            q_.push_back({layer, e, s, std::vector<float>(row, row + n_embd_)});
            any = true;
        }
        if (any) cv_.notify_one();
    }
    /// The scales [layers][experts] into `out` when one changed since the last call.
    bool scales(float* out) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!changed_) return false;
        changed_ = false;
        std::copy(scale_.begin(), scale_.end(), out);
        return true;
    }
    /// Waits until the queue is empty and the last sample is in (tests).
    void drain() {
        std::unique_lock<std::mutex> lk(mu_);
        idle_.wait(lk, [this] { return q_.empty() && !busy_; });
    }
    std::string report() {
        std::lock_guard<std::mutex> lk(mu_);
        double ee = 0.0, raw = 0.0, fit = 0.0;
        for (const Sums& g : layer_)
            if (g.n > 0) { ee += g.ee; raw += g.miss(1.0); fit += g.miss(g.scale()); }
        long long own = 0;
        for (const Sums& g : expert_) own += g.ready();
        char b[384];
        std::snprintf(b, sizeof b, "%lld stand-ins, %lld computed beside the router's expert (%lld dropped, %lld not available); their output "
                                   "misses it by %.1f%%, by %.1f%% with the layer's scale; %lld experts have a scale of their own",
                      (long long) moves_, (long long) done_, (long long) dropped_, (long long) failed_,
                      ee > 0.0 ? 100.0 * std::sqrt(raw / ee) : 0.0, ee > 0.0 ? 100.0 * std::sqrt(fit / ee) : 0.0, own);
        return b;
    }

private:
    struct Job {
        int64_t layer;
        int32_t e, s;
        std::vector<float> x;
    };
    static constexpr size_t kQueue = 64;

    void loop() {
        std::vector<float> ye((size_t) n_embd_), ys((size_t) n_embd_);
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [this] { return stop_ || !q_.empty(); });
            if (stop_) return;
            const Job j = std::move(q_.front());
            q_.pop_front();
            busy_ = true;
            lk.unlock();
            double sxy = 0.0, sxx = 0.0, syy = 0.0;
            bool ok = eval_(j.layer, j.e, j.x.data(), ye.data()) && eval_(j.layer, j.s, j.x.data(), ys.data());
            for (size_t i = 0; ok && i < ye.size(); ++i) {
                sxy += (double) ys[i] * (double) ye[i];
                sxx += (double) ys[i] * (double) ys[i];
                syy += (double) ye[i] * (double) ye[i];
            }
            ok = ok && std::isfinite(sxy) && std::isfinite(sxx) && std::isfinite(syy);
            lk.lock();
            if (ok) {
                Sums& own = expert_[(size_t) (j.layer * experts_ + j.e)];
                Sums& all = layer_[(size_t) j.layer];
                own.add(sxy, sxx, syy);
                all.add(sxy, sxx, syy);
                const float c = own.ready() ? (float) own.scale() : all.ready() ? (float) all.scale() : 1.0f;
                float& t = scale_[(size_t) (j.layer * experts_ + j.e)];
                if (t != c) { t = c; changed_ = true; }
                ++done_;
            } else {
                ++failed_;
            }
            busy_ = false;
            if (q_.empty()) idle_.notify_all();
        }
    }

    const int64_t experts_, n_embd_;
    const int every_;
    const Eval eval_;
    int64_t moves_ = 0;   // the window's thread only
    std::mutex mu_;       // the rest
    std::condition_variable cv_, idle_;
    std::deque<Job> q_;
    std::vector<Sums> layer_, expert_;
    std::vector<float> scale_;
    int64_t done_ = 0, dropped_ = 0, failed_ = 0;
    bool changed_ = false, busy_ = false, stop_ = false;
    std::thread th_;
};

}  // namespace strata::core
