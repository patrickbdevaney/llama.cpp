#pragma once

// DeepSeek-V4.1 Engram row file vs model: same base checkpoint? (Thor patch, header-only, see llamacpp/ENGRAM_ROWFILE.md)
// The .v41rows header holds the source shard sha256 (bytes 52..84) and the base revision (bytes 148..188).
// The model side comes from the GGUF keys deepseek41.engram.source_sha256 and deepseek41.reap.source_revision.
// Mismatch is fatal. Unknown on either side: warn and continue.
// LLAMA_ENGRAM_SKIP_REV_CHECK=1 skips the check. LLAMA_ENGRAM_EXPECT_REV=<rev> overrides the GGUF revision (7+ char prefix matches).

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace deepseek41_engram_revcheck {

static constexpr int SRC_SHA_OFF = 52;
static constexpr int SRC_SHA_LEN = 32;
static constexpr int REV_OFF     = 148;
static constexpr int REV_LEN     = 40;

enum class verdict { ok, skipped, unknown, mismatch };

struct result {
    verdict     v = verdict::ok;
    std::string msg;   // the warning or error text; empty when ok
};

inline std::string lower(std::string s) {
    for (auto & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = (char) (c - 'A' + 'a');
        }
    }
    return s;
}

inline std::string header_revision(const uint8_t * hdr) {
    std::string s;
    for (int i = 0; i < REV_LEN && hdr[REV_OFF + i]; ++i) {
        s += (char) hdr[REV_OFF + i];
    }
    return s;
}

// empty when all zero (not recorded)
inline std::string header_src_sha(const uint8_t * hdr) {
    static const char * hx = "0123456789abcdef";
    std::string s;
    bool any = false;
    for (int i = 0; i < SRC_SHA_LEN; ++i) {
        const uint8_t b = hdr[SRC_SHA_OFF + i];
        any |= b != 0;
        s += hx[b >> 4];
        s += hx[b & 15];
    }
    return any ? s : std::string();
}

// a short git sha matches its full form
inline bool rev_match(const std::string & a_, const std::string & b_) {
    const std::string a = lower(a_), b = lower(b_);
    if (a == b) {
        return true;
    }
    const size_t n = std::min(a.size(), b.size());
    return n >= 7 && a.compare(0, n, b, 0, n) == 0;
}

// skip / env_rev: the env values, nullptr = unset
inline result check(const uint8_t * hdr, const std::string & path, std::string want_rev, const std::string & want_sha,
                    const char * skip, const char * env_rev) {
    result r;
    const std::string have_rev = header_revision(hdr);
    const std::string have_sha = header_src_sha(hdr);
    if (skip && *skip && *skip != '0') {
        r.v   = verdict::skipped;
        r.msg = "LLAMA_ENGRAM_SKIP_REV_CHECK is set: not checking " + path + " (revision " +
                (have_rev.empty() ? std::string("<none>") : have_rev) + ") against the model";
        return r;
    }
    if (env_rev && *env_rev) {
        want_rev = env_rev;
    }
    std::string unknown;
    if (!want_rev.empty() && !have_rev.empty()) {
        if (!rev_match(have_rev, want_rev)) {
            r.v   = verdict::mismatch;
            r.msg = "engram row file " + path + " was built from revision " + have_rev + ", but the model expects " +
                    want_rev + " (LLAMA_ENGRAM_SKIP_REV_CHECK=1 skips this check)";
            return r;
        }
    } else {
        unknown = want_rev.empty() ? "the model records no base revision" : "the row file records no revision";
    }
    if (!want_sha.empty() && !have_sha.empty()) {
        if (lower(want_sha) != have_sha) {
            r.v   = verdict::mismatch;
            r.msg = "engram row file " + path + " was built from source shard sha256 " + have_sha +
                    ", but the model expects " + lower(want_sha) + " (LLAMA_ENGRAM_SKIP_REV_CHECK=1 skips this check)";
            return r;
        }
        return r;   // shard sha alone identifies the rows
    }
    if (!unknown.empty()) {
        r.v   = verdict::unknown;
        r.msg = path + ": " + unknown + ", so it cannot be checked against the model (row file revision " +
                (have_rev.empty() ? std::string("<none>") : have_rev) + ")";
    }
    return r;
}

inline result check_env(const uint8_t * hdr, const std::string & path, const std::string & want_rev,
                        const std::string & want_sha) {
    return check(hdr, path, want_rev, want_sha, getenv("LLAMA_ENGRAM_SKIP_REV_CHECK"), getenv("LLAMA_ENGRAM_EXPECT_REV"));
}

} // namespace deepseek41_engram_revcheck
