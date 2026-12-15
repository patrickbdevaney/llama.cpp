#pragma once

// Portable positional reads for the DeepSeek-V4.1 side stores (Engram row files, tiered tail experts).
//
//   Linux / BSD : open(O_RDONLY | O_DIRECT) when the platform defines O_DIRECT and the caller asks for it, else a
//                 buffered open; pread().
//   macOS       : no O_DIRECT; buffered open + fcntl(F_NOCACHE, 1) (bypasses the unified buffer cache), pread().
//   Windows     : _open(_O_RDONLY | _O_BINARY) + ReadFile() on the CRT handle with an OVERLAPPED offset (positional,
//                 thread safe, no shared file pointer). No unbuffered mode (FILE_FLAG_NO_BUFFERING needs sector-
//                 aligned buffers for every read; not worth a second code path here).
// Only the Linux branch is compiled and tested in this fork's CI-less workflow; the macOS and Windows branches follow
// the platform documentation and have not been built (G384_TIERED.md).

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <fcntl.h>
#    include <io.h>
#    include <malloc.h>
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <unistd.h>
#endif

struct deepseek41_pfile {
    int  fd     = -1;
    bool direct = false;   // O_DIRECT in effect: offsets, lengths and buffers must be aligned to `align`
    std::string path;

    deepseek41_pfile() = default;
    deepseek41_pfile(const deepseek41_pfile &) = delete;
    deepseek41_pfile & operator=(const deepseek41_pfile &) = delete;
    deepseek41_pfile(deepseek41_pfile && o) noexcept : fd(o.fd), direct(o.direct), path(std::move(o.path)) { o.fd = -1; }
    deepseek41_pfile & operator=(deepseek41_pfile && o) noexcept {
        if (this != &o) { close(); fd = o.fd; direct = o.direct; path = std::move(o.path); o.fd = -1; }
        return *this;
    }
    ~deepseek41_pfile() { close(); }

    // want_direct: try O_DIRECT first (Linux); falls back to a buffered open when the filesystem refuses it
    void open(const std::string & p, bool want_direct) {
        close();
        path = p;
#if defined(_WIN32)
        (void) want_direct;
        fd = ::_open(p.c_str(), _O_RDONLY | _O_BINARY);
        direct = false;
#else
#    if defined(O_DIRECT)
        if (want_direct) {
            fd = ::open(p.c_str(), O_RDONLY | O_DIRECT);
            direct = fd >= 0;
        }
#    else
        (void) want_direct;
#    endif
        if (fd < 0) {
            fd = ::open(p.c_str(), O_RDONLY);
            direct = false;
#    if defined(__APPLE__) && defined(F_NOCACHE)
            if (fd >= 0 && want_direct) {
                (void) fcntl(fd, F_NOCACHE, 1);
            }
#    endif
        }
#endif
        if (fd < 0) {
            throw std::runtime_error("cannot open " + p + ": " + strerror(errno));
        }
    }

    void close() {
        if (fd >= 0) {
#if defined(_WIN32)
            ::_close(fd);
#else
            ::close(fd);
#endif
            fd = -1;
        }
    }

    // one positional read; returns bytes read (0 at EOF), -1 on error (errno set where the platform has it)
    int64_t pread_once(void * dst, size_t len, uint64_t off) const {
#if defined(_WIN32)
        HANDLE h = (HANDLE) _get_osfhandle(fd);
        if (h == INVALID_HANDLE_VALUE) {
            errno = EBADF;
            return -1;
        }
        OVERLAPPED ov = {};
        ov.Offset     = (DWORD) (off & 0xffffffffu);
        ov.OffsetHigh = (DWORD) (off >> 32);
        const DWORD want = (DWORD) (len > 0x40000000u ? 0x40000000u : len);
        DWORD got = 0;
        if (!ReadFile(h, dst, want, &got, &ov)) {
            if (GetLastError() == ERROR_HANDLE_EOF) {
                return 0;
            }
            errno = EIO;
            return -1;
        }
        return (int64_t) got;
#else
        return (int64_t) ::pread(fd, dst, len, (off_t) off);
#endif
    }

    // read exactly len bytes at off (retries short reads and EINTR); throws on error or EOF
    void pread_full(void * dst, size_t len, uint64_t off) const {
        size_t got = 0;
        while (got < len) {
            const int64_t r = pread_once((uint8_t *) dst + got, len - got, off + got);
            if (r < 0 && errno == EINTR) {
                continue;
            }
            if (r <= 0) {
                throw std::runtime_error("read of " + std::to_string(len) + " B at " + std::to_string(off) + " from " + path +
                                         " failed: " + (r < 0 ? strerror(errno) : "unexpected end of file"));
            }
            got += (size_t) r;
        }
    }
};

// aligned host buffers (O_DIRECT needs the destination aligned too)
static inline void * deepseek41_aligned_alloc(size_t align, size_t size) {
#if defined(_WIN32)
    return _aligned_malloc(size, align);
#else
    void * p = nullptr;
    return posix_memalign(&p, align, size) == 0 ? p : nullptr;
#endif
}

static inline void deepseek41_aligned_free(void * p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}
