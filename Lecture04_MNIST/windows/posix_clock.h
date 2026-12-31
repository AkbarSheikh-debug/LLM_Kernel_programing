// Windows only. v3.c, v4.cu and v5.cu use the Linux timer clock_gettime().
// The compile command adds this file, so the lecture code stays unchanged.
#pragma once
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <time.h>

#define CLOCK_MONOTONIC 1

static __inline int clock_gettime(int clock_id, struct timespec *ts) {
    LARGE_INTEGER frequency, now;
    (void)clock_id;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&now);
    ts->tv_sec = (time_t)(now.QuadPart / frequency.QuadPart);
    ts->tv_nsec = (long)((now.QuadPart % frequency.QuadPart) * 1000000000LL / frequency.QuadPart);
    return 0;
}
#endif
