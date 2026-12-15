// CPU check of src/models/deepseek41-engram-revcheck.h with fake .v41rows files (no ggml, no GPU).
//   g++ -O2 -std=c++17 -I src/models thor/test-engram-revcheck.cpp -o /tmp/test-engram-revcheck
//   /tmp/test-engram-revcheck <scratch dir> [<real rows dir> <rev of those rows> <other rev>]
#include "deepseek41-engram-revcheck.h"
#include "deepseek41-engram-rowstore.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace deepseek41_engram_revcheck;

static int fails = 0;

static void expect(bool ok, const char * what, const result & r) {
    printf("%-52s %s%s%s\n", what, ok ? "PASS" : "FAIL", r.msg.empty() ? "" : "  | ", r.msg.c_str());
    fails += !ok;
}

static const char * REV_A = "1bae0e1088993b9b82de08f59de5be5a34e42170";
static const char * REV_B = "1589ebaad349c28fa53ee02584ff0b48c1728522";
static const char * SHA_A = "76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5";
static const char * SHA_B = "d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf";

// header + 2 rows, layout of ops/s09_engram_rowfile.py header()
static std::string write_rows(const std::string & dir, const char * name, const char * rev, const char * sha) {
    std::vector<uint8_t> h(4096 + 2*264, 0);
    memcpy(h.data(), "V41ENGR1", 8);
    const uint32_t u[2] = {1, 1};             memcpy(&h[8], u, 8);
    const uint64_t n = 2;                     memcpy(&h[16], &n, 8);
    const uint32_t v[5] = {256, 8, 264, 1, 1}; memcpy(&h[24], v, 20);
    const uint64_t off = 4096;                memcpy(&h[44], &off, 8);
    for (int i = 0; sha && i < 32; ++i) {
        sscanf(sha + 2*i, "%2hhx", &h[52 + i]);
    }
    if (rev) {
        memcpy(&h[148], rev, strlen(rev));
    }
    const std::string p = dir + "/" + name;
    std::ofstream(p, std::ios::binary).write((const char *) h.data(), h.size());
    return p;
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "/tmp";
    // read through the real reader, so its header copy is what the loader passes on
    deepseek41_engram_rowstore a(write_rows(dir, "a.v41rows", REV_A, SHA_A), 1);
    deepseek41_engram_rowstore none(write_rows(dir, "none.v41rows", nullptr, nullptr), 1);
    const uint8_t * A = a.header.data();
    const result ok0;

    expect(a.header.size() == 4096 && header_revision(A) == REV_A && header_src_sha(A) == SHA_A, "rowstore keeps the header", ok0);
    result r;
    r = check(A, "a", REV_A, SHA_A, nullptr, nullptr); expect(r.v == verdict::ok, "same base: accept", r);
    r = check(A, "a", REV_B, SHA_B, nullptr, nullptr);
    expect(r.v == verdict::mismatch && r.msg.find(REV_A) != std::string::npos && r.msg.find(REV_B) != std::string::npos, "other base: refuse, both revs named", r);
    r = check(A, "a", REV_A, SHA_B, nullptr, nullptr);
    expect(r.v == verdict::mismatch && r.msg.find(SHA_A) != std::string::npos && r.msg.find(SHA_B) != std::string::npos, "same rev, other shard sha: refuse", r);
    r = check(A, "a", REV_A, "", nullptr, nullptr);    expect(r.v == verdict::ok, "old GGUF (rev only): accept", r);
    r = check(A, "a", "", SHA_A, nullptr, nullptr);    expect(r.v == verdict::ok, "sha only, matches: accept", r);
    r = check(A, "a", "", "", nullptr, nullptr);       expect(r.v == verdict::unknown, "GGUF without keys: warn, continue", r);
    r = check(none.header.data(), "none", REV_A, SHA_A, nullptr, nullptr);
    expect(r.v == verdict::unknown, "row file records nothing: warn, continue", r);
    r = check(A, "a", REV_B, SHA_B, "1", nullptr);     expect(r.v == verdict::skipped, "SKIP_REV_CHECK=1: skip", r);
    r = check(A, "a", REV_B, "", "0", nullptr);        expect(r.v == verdict::mismatch, "SKIP_REV_CHECK=0: still checks", r);
    r = check(A, "a", "", "", nullptr, "1bae0e1");     expect(r.v == verdict::ok, "EXPECT_REV short prefix: accept", r);
    r = check(A, "a", REV_B, "", nullptr, REV_A);      expect(r.v == verdict::ok, "EXPECT_REV overrides the GGUF key", r);
    r = check(A, "a", "", "", nullptr, "1589eba");     expect(r.v == verdict::mismatch, "EXPECT_REV other base: refuse", r);
    r = check(A, "a", "", "", nullptr, "1ba");         expect(r.v == verdict::mismatch, "EXPECT_REV < 7 chars: no match", r);

    if (argc > 4) {
        for (int L : {1, 14}) {
            deepseek41_engram_rowstore s(std::string(argv[2]) + "/engram_L" + std::to_string(L) + ".v41rows", (uint32_t) L);
            r = check(s.header.data(), s.path, argv[3], "", nullptr, nullptr); expect(r.v == verdict::ok, "real rows vs own rev", r);
            r = check(s.header.data(), s.path, argv[4], "", nullptr, nullptr); expect(r.v == verdict::mismatch, "real rows vs other rev", r);
        }
    }
    printf("%s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
