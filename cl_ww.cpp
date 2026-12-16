/*
	Copyright (C) 2026 Bryan Little

	This file is part of WWCL.

	WWCL is free software: you can redistribute it and/or modify
	it under the terms of the GNU General Public License as published by
	the Free Software Foundation, either version 3 of the License, or
	(at your option) any later version.

	WWCL is distributed in the hope that it will be useful,
	but WITHOUT ANY WARRANTY; without even the implied warranty of
	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
	GNU General Public License for more details.

	You should have received a copy of the GNU General Public License
	along with WWCL.  If not, see <https://www.gnu.org/licenses/>.
*/

/*
	WWCL
	by Bryan Little, Dec 2026
*/

#ifdef _WIN32
#include "C:\msys64\usr\bin\include\pari\pari.h"
#undef long
#undef labs
#else
#include "/home/bryan/paribuild/include/pari/pari.h"
//#include "/home/bryan/pari-2.17.3/src/headers/pari.h"
#endif

#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cinttypes>
#include <climits>
#include <math.h>
#include <ctime>
#include <chrono>
#include <algorithm>
#include <vector>
#include <string>

#include "boinc_api.h"
#include "boinc_opencl.h"
#include "ocl.h"

// console width and mode for the status line.  After the BOINC headers: on Windows they include
// winsock2.h, which has to come before windows.h.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>		// _chsize_s, _fileno, _commit
#ifndef ENABLE_VIRTUAL_TERMINAL_PROCESSING
#define ENABLE_VIRTUAL_TERMINAL_PROCESSING 0x0004
#endif
#else
#include <sys/ioctl.h>
#include <sys/stat.h>	// stat (same_file)
#endif

#include "clearresult.h"
#include "getsegprimes.h"
#include "clearn.h"
#include "wieferich.h"
#include "wallsunsun.h"
#include "common.h"

#include "cl_ww.h"
#include "sieve_primes.h"
#include "log.h"

#define BITMAP_WORDS 4096
#define BITMAP_BITS (BITMAP_WORDS * 32)
#define BITMAP_RANGE (BITMAP_BITS * 2)
#define QUEUE_SECONDS 0.1	// target depth of the kernel queue: GPU work queued ahead of the CPU
#define QUEUE_MAX 100		// largest batch of segments

// sieve primes below this are crossed off in local memory by getsegprimes, larger ones by sievelarge
// (with the presieve of 3..59 the fastest split of a benchmark on an RTX 5090, Dec 2026)
#define SIEVE_MEDIUM 524288

// the table starts with the odd primes 61..113 (getsegprimes presieves 3..59), then the generated ones from 127
#define TABLE_SMALL 13
static const uint32_t g_table_small[TABLE_SMALL] = { 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113 };

// work-group size of getsegprimes, wieferich and wallsunsun (reqd_work_group_size in the kernels)
#define SIEVE_LS 256
#define TEST_LS 256

// host index of the sieve prime table: per host sieve segment, its largest number and the prime count up to it
static std::vector<uint32_t> g_sp_seg_hi, g_sp_seg_count;

static inline const char *uint128_to_str(__uint128_t x, char buf[40])
{
	char *p = buf + 39;
	*p = '\0';

	do
	{
		const unsigned digit = (unsigned)(x % 10);
		x /= 10;
		*--p = (char)('0' + digit);
	}
	while(x != 0);

	return p;
}

void handle_trickle_up(workStatus & st){
	if(boinc_is_standalone()) return;
	uint64_t now = (uint64_t)time(NULL);
	if( (now-st.last_trickle) > 86400 ){	// Once per day
		st.last_trickle = now;
		double progress = boinc_get_fraction_done();
		double cpu;
		boinc_wu_cpu_time(cpu);
		APP_INIT_DATA init_data;
		boinc_get_init_data(init_data);
		double run = boinc_elapsed_time() + init_data.starting_elapsed_time;
		char trickle_msg[512];
		sprintf(trickle_msg, "<trickle_up>\n"
			"   <progress>%lf</progress>\n"
			"   <cputime>%lf</cputime>\n"
			"   <runtime>%lf</runtime>\n"
			"</trickle_up>\n",
			progress, cpu, run  );
		char variety[64];
		sprintf(variety, "ww_progress");
		boinc_send_trickle_up(variety, trickle_msg);
	}
}

// Status line, standalone runs on a terminal only (nothing is written when stdout is a file or
// a pipe, so logs do not fill with carriage returns):
//   45.2%  p 36893491267419168769  43.40 Gp/s  ETA 00:38:22
// Updated in place every 2 seconds, fitted to the console's current width: in a narrow window the
// p value, then the rate are left out, and the line never reaches the last column, so it never
// wraps.  With erase codes (Linux terminals, Windows 10 and later with virtual terminal
// processing turned on) each update erases the rest of the line, and after the window has been
// made narrower it also erases the rows the console re-wrapped the old line onto.
struct statusState {
	std::chrono::steady_clock::time_point last;
	__uint128_t last_p;
	double rate;			// p per second, smoothed
};

static int status_len = 0;		// characters of the status line on screen
static int status_width = 0;		// console width when it was written

static bool status_on(){
	static int tty = -1;
	if(tty < 0) tty = isatty(fileno(stdout)) ? 1 : 0;
	return tty == 1 && boinc_is_standalone() && !g_quiet;
}

// console width in columns, 80 if it cannot be read
static int console_width(){
	int w = 0;
#ifdef _WIN32
	CONSOLE_SCREEN_BUFFER_INFO info;
	if(GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &info)) w = info.srWindow.Right - info.srWindow.Left + 1;
#else
	struct winsize ws;
	if(ioctl(fileno(stdout), TIOCGWINSZ, &ws) == 0) w = ws.ws_col;
#endif
	return (w > 0) ? w : 80;
}

// true if the console takes the cursor and erase codes (ESC [ A, ESC [ J, ESC [ K)
static bool console_vt(){
	static int vt = -1;
	if(vt < 0){
#ifdef _WIN32
		HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
		DWORD mode = 0;
		vt = (GetConsoleMode(h, &mode) &&
		      ((mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) || SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING))) ? 1 : 0;
#else
		const char *term = getenv("TERM");
		vt = (term && strcmp(term, "dumb") != 0) ? 1 : 0;
#endif
	}
	return vt == 1;
}

// Back to the start of the status line.  If the window was made narrower than the line, the
// console has re-wrapped it onto several rows and the cursor is on the last: go up to the first.
static void status_home(int width){
	printf("\r");
	if(console_vt() && status_len && width < status_width && status_len >= width){
		const int rows = (status_len + width - 1) / width;
		if(rows > 1) printf("\x1b[%dA", rows - 1);
	}
}

// erase the status line before other output
static void status_clear(){
	if(!status_len) return;
	const int width = console_width();
	status_home(width);
	if(console_vt()) printf("\x1b[J");
	else printf("%*s\r", std::min(status_len, width - 1), "");
	fflush(stdout);
	status_len = 0;
}

static void print_status(const workStatus &st, statusState &ss){
	if(!status_on()) return;
	const auto now = std::chrono::steady_clock::now();
	const double dt = std::chrono::duration<double>(now - ss.last).count();
	if(dt <= 0) return;
	const double inst = (double)(st.p - ss.last_p) / dt;
	ss.rate = (ss.rate > 0) ? 0.7 * ss.rate + 0.3 * inst : inst;
	ss.last = now;
	ss.last_p = st.p;

	const __uint128_t total = st.pmax - st.pmin;
	const double frac = total ? std::min(1.0, (double)(st.p - st.pmin) / (double)total) : 1.0;

	// rate: 43.40 Gp/s
	const char *units[] = {"", "k", "M", "G", "T", "P"};
	double r = ss.rate;
	int u = 0;
	while(r >= 1000.0 && u < 5){ r /= 1000.0; ++u; }

	// time left: 00:38:22, or 3d 04:12 from one day on
	char eta[32];
	const double left = (ss.rate > 0) ? (double)(st.pmax - st.p) / ss.rate : -1;
	if(left < 0 || left > 99.0 * 86400) snprintf(eta, sizeof(eta), "--:--:--");
	else{
		const uint64_t t = (uint64_t)(left + 0.5);
		const unsigned d = (unsigned)(t / 86400), h = (unsigned)(t / 3600 % 24), m = (unsigned)(t / 60 % 60), sec = (unsigned)(t % 60);
		if(d) snprintf(eta, sizeof(eta), "%ud %02u:%02u", d, h, m);
		else snprintf(eta, sizeof(eta), "%02u:%02u:%02u", h, m, sec);
	}

	// the widest line that fits: all, without p, without p and rate
	char pbuf[40];
	const char *pstr = uint128_to_str(st.p, pbuf);
	const int width = console_width(), usable = width - 1;
	char line[160];
	int len = snprintf(line, sizeof(line), "%5.1f%%  p %s  %.2f %sp/s  ETA %s", frac * 100.0, pstr, r, units[u], eta);
	if(len > usable) len = snprintf(line, sizeof(line), "%5.1f%%  %.2f %sp/s  ETA %s", frac * 100.0, r, units[u], eta);
	if(len > usable) len = snprintf(line, sizeof(line), "%5.1f%%  ETA %s", frac * 100.0, eta);
	if(len > usable){ len = (usable > 0) ? usable : 0; line[len] = 0; }

	status_home(width);
	if(console_vt()) printf("\x1b[J%s", line);		// erase from the line start to the end of the screen
	else{
		int pad = std::min(status_len, usable) - len;		// spaces over a longer previous line
		printf("%s%*s", line, (pad > 0) ? pad : 0, "");
	}
	fflush(stdout);
	status_len = len;
	status_width = width;
}

// The physical file name of a logical one (under BOINC a link in the slot directory, standalone the
// name itself).  Stops with an error if it cannot be resolved, or if the name does not fit the buffer
// (it would be cut short and name another file).
static void resolve_file_name(const char *name, char *resolved, size_t size){
	const bool ok = name != NULL && strlen(name) < size - 1
		&& boinc_resolve_filename(name, resolved, (int)size) == 0 && strlen(resolved) < size - 1;
	if(!ok){
		fprintf(stderr, "Error: cannot resolve the file name %s\n", name ? name : "(none)");
		printf("Error: cannot resolve the file name %s\n", name ? name : "(none)");
		exit(EXIT_FAILURE);
	}
}

// fopen of a (BOINC logical) file name: resolved to the physical name first, stops with an error if
// it cannot be resolved; NULL if the file cannot be opened
FILE *my_fopen(const char * filename, const char * mode){
	char resolved_name[512];
	resolve_file_name(filename, resolved_name, sizeof(resolved_name));
	return boinc_fopen(resolved_name,mode);
}

#ifndef _WIN32
// Absolute name of a file that need not exist yet: the real path of its directory (which exists if
// the file can be created there; symbolic links and . or .. resolved) and the last name component.
static bool absolute_file_name(const char *name, std::string &out){
	const char *slash = strrchr(name, '/');
	std::string dir = slash ? std::string(name, slash - name) : std::string(".");
	if(dir.empty()) dir = "/";
	char *real = realpath(dir.c_str(), NULL);
	if(real == NULL) return false;
	out = std::string(real) + "/" + (slash ? slash + 1 : name);
	free(real);
	return true;
}
#endif

// True if the two names are the same file, whether or not it exists yet: the same resolved name,
// the same file under another name (POSIX: the same device and inode if both exist, otherwise the
// same absolute name; Windows: the same full path, in any case).
static bool same_file(const char *a, const char *b){
	char ra[512], rb[512];
	resolve_file_name(a, ra, sizeof(ra));
	resolve_file_name(b, rb, sizeof(rb));
	if(strcmp(ra, rb) == 0) return true;
#ifdef _WIN32
	char fa[_MAX_PATH], fb[_MAX_PATH];
	return _fullpath(fa, ra, sizeof(fa)) != NULL && _fullpath(fb, rb, sizeof(fb)) != NULL && _stricmp(fa, fb) == 0;
#else
	struct stat sa, sb;
	if(stat(ra, &sa) == 0 && stat(rb, &sb) == 0) return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
	std::string fa, fb;
	return absolute_file_name(ra, fa) && absolute_file_name(rb, fb) && fa == fb;
#endif
}

// Write a file's buffered data to the disk itself, not just to the operating system's cache, so
// that it survives a power loss: the result file before the checkpoint that counts its lines, and the
// checkpoint before the next one is written to the other state file.
static bool sync_file(FILE *f){
	if(fflush(f) != 0) return false;
#ifdef _WIN32
	return _commit(_fileno(f)) == 0;
#else
	return fsync(fileno(f)) == 0;
#endif
}

// sync_file, then fclose even if the sync failed.  Two statements: the operands of | or || would
// not give the needed order (| is unsequenced, || skips fclose).
static bool sync_and_close_file(FILE *f){
	bool ok = sync_file(f);
	if(fclose(f) != 0) ok = false;
	return ok;
}

void cleanup( progData & pd, searchData & sd, workStatus & st ){
	ocl_free(pd.d_result);
	ocl_free(pd.d_cksum);
	ocl_free(pd.d_primecount);
	ocl_free(pd.d_total_pcnt);
	ocl_free(pd.d_offset);
	ocl_free(pd.d_prime);
	ocl_free(pd.d_sp);
	ocl_free(pd.d_j0);
	ocl_free(pd.d_bits);

	ocl_release(pd.clearresult);
	ocl_release(pd.clearn);
	ocl_release(pd.getsegprimes);
	ocl_release(pd.sievelarge);
	ocl_release(pd.wieferich);
	ocl_release(pd.wallsunsun);
}

// checkpoint damage check: the sum of the fields
static uint64_t state_sum(const workStatus &st){
	auto u128 = [](__uint128_t x) -> uint64_t { return (uint64_t)x + (uint64_t)(x >> 64); };
	return (uint64_t)st.version + st.scaled + u128(st.pmin) + u128(st.pmax) + u128(st.p) + st.primecount + st.resultcount
		+ st.last_trickle + st.sieved + st.threshold + st.checksum.lo + st.checksum.mid + st.checksum.hi;
}

// Read one checkpoint file into stat.  Returns true if it can be used for this run: the same
// program version and work unit (p range, threshold and whether it is scaled with p, which decides
// the results written), not damaged, and with a position in
// [pmin, pmax] (pmax itself is not tested, p == pmax is a complete work unit).
static bool load_state(const char *name, workStatus &stat, const workStatus &st){
	FILE *in = my_fopen(name, "rb");
	if(in == NULL) return false;
	memset(&stat, 0, sizeof(stat));
	const size_t got = fread(&stat, 1, sizeof(workStatus), in);
	const bool longer = (got == sizeof(workStatus)) && fgetc(in) != EOF;	// data after the checkpoint
	fclose(in);
	const char *why = NULL;
	if(got >= sizeof(uint32_t) && stat.version != CHECKPOINT_VERSION)
		why = "was written by another program version";
	else if(got != sizeof(workStatus) || longer)
		why = "is damaged (wrong size)";	// the layout only changes with CHECKPOINT_VERSION: cut short or longer
	else if(stat.pmin != st.pmin || stat.pmax != st.pmax || stat.threshold != st.threshold || stat.scaled != st.scaled)
		why = "is for a different work unit";
	else if(state_sum(stat) != stat.state_sum)
		why = "is damaged (checksum mismatch)";
	else if(stat.p < stat.pmin || stat.p > stat.pmax || stat.resultcount > 2 * stat.primecount)	// a Wieferich and a WSS result per prime at most
		why = "is damaged (position or result count out of range)";
	else if(stat.primecount > stat.sieved)	// every PRP is a candidate of the sieve
		why = "is damaged (more PRPs than candidates)";
	if(why){
		fprintf(stderr,"Warning: checkpoint %s %s, not used\n", name, why);
		printf("Warning: checkpoint %s %s, not used\n", name, why);
		return false;
	}
	return true;
}

// checkpoint file A or B (the self test uses its own names)
static const char *state_file_name(const searchData &sd, bool a){
	if(sd.test) return a ? TEST_STATE_FILENAME_A : TEST_STATE_FILENAME_B;
	return a ? STATE_FILENAME_A : STATE_FILENAME_B;
}

// Binary checkpoint files with a damage check (state_sum).  Writes the checkpoint to the state file
// not written last time (A and B alternate, so a write cut short leaves the other, older one).
// Returns false if it could not be written: the program goes on, and BOINC is not told that a
// checkpoint was completed.
bool write_state( workStatus & st, searchData & sd ){

	st.version = CHECKPOINT_VERSION;
	st.state_sum = state_sum(st);

	const char *name = state_file_name(sd, sd.write_state_a_next);
	FILE *out = my_fopen(name, "wb");
	if(out == NULL){
		fprintf(stderr,"Warning: cannot open the checkpoint file %s, continuing\n", name);
		printf("Warning: cannot open the checkpoint file %s, continuing\n", name);
		return false;
	}
	// synced to the disk before it is relied on: the next checkpoint overwrites the other file
	bool ok = fwrite(&st, sizeof(workStatus), 1, out) == 1;
	if(!sync_and_close_file(out)) ok = false;
	if(!ok){
		fprintf(stderr,"Warning: cannot write the checkpoint file %s, continuing\n", name);
		printf("Warning: cannot write the checkpoint file %s, continuing\n", name);
		return false;
	}
	sd.write_state_a_next = !sd.write_state_a_next;		// write the other state file next time
	return true;
}

int read_state( workStatus & st, searchData & sd ){

	workStatus stat_a, stat_b;
	bool good_state_a = load_state(state_file_name(sd, true), stat_a, st);
	bool good_state_b = load_state(state_file_name(sd, false), stat_b, st);

	// If both state files are OK, check which is the most recent
	if (good_state_a && good_state_b)
	{
		if (stat_a.p > stat_b.p)
			good_state_b = false;
		else
			good_state_a = false;
	}

	// Use data from the most recent state file
	if (good_state_a && !good_state_b)
	{
		memcpy(&st, &stat_a, sizeof(workStatus));
		sd.write_state_a_next = false;
		msg("Resuming from checkpoint %s\n", state_file_name(sd, true));
		return 1;
	}
	if (good_state_b && !good_state_a)
	{
		memcpy(&st, &stat_b, sizeof(workStatus));
		sd.write_state_a_next = true;
		msg("Resuming from checkpoint %s\n", state_file_name(sd, false));
		return 1;
	}

	// If we got here, neither state file was good
	return 0;
}

void checkpoint( workStatus & st, searchData & sd ){
	if(sd.test) return;		// the self test runs many short searches: no state files, no trickles
	handle_trickle_up( st );
	if( write_state( st, sd ) ){
		if(boinc_is_standalone()){
			char buf[40];
			msg_out("Checkpoint at p = %s\n", uint128_to_str(st.p, buf));
		}
		boinc_checkpoint_completed();
	}
}

// Sleep in 1 ms steps until the event completes.  An event that ends with an error (a negative
// execution status, e.g. a kernel that faulted) stops the program with an error.  Not released.
static void wait_for_event(cl_event event){
#ifndef _WIN32
	struct timespec sleep_time;
	sleep_time.tv_sec  = 0;
	sleep_time.tv_nsec = 1000000;	// 1ms
#endif
	while(true){
#ifdef _WIN32
		Sleep(1);
#else
		nanosleep(&sleep_time, NULL);
#endif
		cl_int info = CL_QUEUED;
		const cl_int err = clGetEventInfo(event, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(cl_int), &info, NULL);
		if(err != CL_SUCCESS) ocl_fail("clGetEventInfo", err);
		if(info < 0){
			clReleaseEvent(event);
			ocl_fail("a GPU command", info);	// the negative execution status is an OpenCL error code
		}
		if(info == CL_COMPLETE) return;
	}
}

// wait until every command queued so far has completed
void sleepCPU(oclDevice hardware){

	cl_event kernelsDone;
	cl_int err;

	boinc_begin_critical_section();

	err = clEnqueueMarker( hardware.queue, &kernelsDone);	// OpenCL 1.1 (clEnqueueMarkerWithWaitList from 1.2)
	if(err != CL_SUCCESS) ocl_fail("clEnqueueMarker", err);

	err = clFlush(hardware.queue);
	if(err != CL_SUCCESS) ocl_fail("clFlush", err);

	wait_for_event(kernelsDone);
	ocl_check(clReleaseEvent(kernelsDone), "clReleaseEvent");

	boinc_end_critical_section();
}

// flush the queue and sleep until the event completes, then release it
static void waitOnEvent(oclDevice hardware, cl_event event){
	boinc_begin_critical_section();
	ocl_check(clFlush(hardware.queue), "clFlush");
	wait_for_event(event);
	ocl_check(clReleaseEvent(event), "clReleaseEvent");
	boinc_end_critical_section();
}

// a segment's candidate count above the candidate array: getsegprimes never writes past the array, the count still grows
static void check_candidate_overflow(const searchData &sd, cl_uint largest){
	if(largest > sd.psize){
		fprintf(stderr,"Error: GPU candidate array overflow (%u candidates in a segment, %u allocated)\n", largest, sd.psize);
		printf("Error: GPU candidate array overflow (%u candidates in a segment, %u allocated)\n", largest, sd.psize);
		exit(EXIT_FAILURE);
	}
}

static GEN uint128_to_pari(__uint128_t x)
{
#if defined(__cplusplus)
	static_assert(sizeof(ulong) == sizeof(uint64_t), "PARI ulong is not 64-bit on this build");
#else
	_Static_assert(sizeof(ulong) == sizeof(uint64_t), "PARI ulong is not 64-bit on this build");
#endif

	const uint64_t lo = (uint64_t)x;
	const uint64_t hi = (uint64_t)(x >> 64);

	// Build: hi * 2^64 + lo as a PARI integer.
	GEN n = utoi((ulong)hi);
	n = addii(shifti(n, 64), utoi((ulong)lo));

	return n;
}

void ww_pari_init(){ pari_init(8000000, 0); }
void ww_pari_close(){ pari_close(); }

static int pari_is_prime_u128(__uint128_t x)
{
	pari_sp av = avma;              // save PARI stack pointer

	GEN n = uint128_to_pari(x);
	GEN r = gisprime(n, 0);         // exact primality test

	int is_prime = !gequal0(r);

	avma = av;                      // clear temporary PARI objects
	return is_prime;
}

static inline __uint128_t u96_to_u128(const cl_uint96_t x)
{
	return ((__uint128_t)x.hi  << 64) | ((__uint128_t)x.mid << 32) | (__uint128_t)x.lo;
}

static inline cl_uint96_t u128_to_u96_wrap(const __uint128_t x)
{
	cl_uint96_t r;

	r.lo  = (uint32_t)x;
	r.mid = (uint32_t)(x >> 32);
	r.hi  = (uint32_t)(x >> 64);

	return r;
}

static inline cl_uint96_t add96_wrap(const cl_uint96_t a, const cl_uint96_t b)
{
	const __uint128_t s = u96_to_u128(a) + u96_to_u128(b);

	return u128_to_u96_wrap(s);
}

// sort by p, then |special|, then type.  A strict ordering (0 for equal elements) as qsort requires,
// so the result file order is deterministic.
int resultcompare(const void *a, const void *b)
{
	const result *resA = (const result *)a;
	const result *resB = (const result *)b;

	const cl_uint96_t xa = { resA->lo, resA->mid, resA->hi };
	const cl_uint96_t xb = { resB->lo, resB->mid, resB->hi };

	const __uint128_t pa = u96_to_u128(xa);
	const __uint128_t pb = u96_to_u128(xb);

	if(pa != pb) return (pa > pb) ? 1 : -1;

	// |special| as unsigned: a faulty record can hold INT64_MIN (records are checked after sorting)
	const uint64_t sa = (resA->special < 0) ? 0 - (uint64_t)resA->special : (uint64_t)resA->special;
	const uint64_t sb = (resB->special < 0) ? 0 - (uint64_t)resB->special : (uint64_t)resB->special;
	if(sa != sb) return (sa > sb) ? 1 : -1;

	if(resA->type != resB->type) return (resA->type > resB->type) ? 1 : -1;
	if(resA->special != resB->special) return (resA->special > resB->special) ? 1 : -1;
	return 0;
}

/*
	increase threshold to maintain threshold/p = 1000/2^64
	p = 2^64  -> 1000
	p = 2^65  -> 2000
	p = 2^80  -> 65536000
	p = 2^96  -> 4294967296000
*/
uint64_t scaled_threshold(__uint128_t p)
{
	const __uint128_t y = p * 1000;
	return (uint64_t)((y + (((__uint128_t)1) << 63)) >> 64);
}

// A verified result is written unless the automatic threshold, scaled to this p, rejects it
// (the initial threshold is based on pmax).  The same rule is applied to the result file on resume.
static bool result_within_scaled_threshold(const searchData &sd, __uint128_t p, int64_t special){
	if(sd.test || sd.static_threshold) return true;
	return (uint64_t)llabs((long long)special) <= scaled_threshold(p);
}

// One line of the result file, as getResults writes it (without the newline).
// type: the jacobi symbol (-1 or +1) for a Wieferich result, 2 for a Wall-Sun-Sun result.
static void format_result_line(char *line, size_t size, __uint128_t p, int32_t type, int64_t special){
	char buf[40];
	const char *pstr = uint128_to_str(p, buf);
	if(!special){
		snprintf(line, size, "%s is a %s prime", pstr, (type == 2) ? "WallSunSun" : "Wieferich");
	}
	else if(type == 2){
		snprintf(line, size, "%s is a WallSunSun special instance (+0 %+" PRId64 " p)", pstr, special);
	}
	else{
		snprintf(line, size, "%s is a Wieferich special instance (%+d %+" PRId64 " p)", pstr, type, special);
	}
}

// Verify a result's quotient with GMP on the CPU (the callers check primality with PARI first).
// Returns NULL if it is valid, or why not.  type == 3 is the GPU's Wall-Sun-Sun self check failure.
static const char *verify_result(__uint128_t p, int32_t type, int64_t special, uint64_t threshold){
	if(type == 2){
		wallsunsun_cpu_result_t r;
		gmp_wallsunsun_fibonacci128(p, &r, threshold);
		// r.quot is 0 when the CPU finds no special instance: check r.special, or a GPU fault giving
		// special 0 (a Wall-Sun-Sun prime) would pass
		if(!r.fibonacci_pass || !r.special || r.quot != special) return "the CPU computes a different Wall-Sun-Sun quotient";
	}
	else if(type == 1 || type == -1){
		wieferich_cpu_result_t r;
		gmp_wieferich_euler128(p, &r, threshold);
		if(!r.euler_pass || !r.special || r.quot != special || r.jacobi != type) return "the CPU computes a different Wieferich quotient";
	}
	else{
		return "unknown result type";
	}
	return NULL;
}

void getResults( progData & pd, workStatus & st, searchData & sd, oclDevice hardware ){

	status_clear();

	char buf[40];

	// copy the totals (candidates, PRPs) and the checksum to host memory, non-blocking
	cl_ulong h_total_pcnt[2];
	ocl_read(hardware, pd.d_total_pcnt, 2*sizeof(cl_ulong), h_total_pcnt, false);
	cl_uint96_t h_cksum;
	ocl_read(hardware, pd.d_cksum, sizeof(cl_uint96_t), &h_cksum, false);

	// copy prime count to host memory, blocking
	cl_uint h_primecount[PRIMECOUNT_WORDS];
	ocl_read(hardware, pd.d_primecount, PRIMECOUNT_WORDS*sizeof(cl_uint), h_primecount);

	// counter word 1 is the largest candidate count of a segment since the last checkpoint
	check_candidate_overflow(sd, h_primecount[1]);

	// the checksum since the last checkpoint
	st.checksum = add96_wrap( st.checksum, h_cksum );

	// totals since the checkpoint: [0] candidates after the sieve (added by wieferich)
	st.sieved += h_total_pcnt[0];

	// [1] PRPs (found by wieferich, added by wallsunsun)
	st.primecount += h_total_pcnt[1];

	const uint32_t resultcount = h_primecount[2];

	// the kernels never write past the result array (store_result in common.cl), the count still grows
	if(resultcount > sd.numresults){
		fprintf(stderr,"Error: result buffer overflow (%u results between checkpoints, %u allocated)\n", resultcount, sd.numresults);
		printf("Error: result buffer overflow (%u results between checkpoints, %u allocated)\n", resultcount, sd.numresults);
		exit(EXIT_FAILURE);
	}

	if(resultcount){

		result *h_result = (result *)malloc(resultcount * sizeof(result));
		if( h_result == NULL ){
			fprintf(stderr,"Error: out of memory (h_result)\n");
			printf("Error: out of memory (h_result)\n");
			exit(EXIT_FAILURE);
		}

		// copy results to host memory, blocking
		ocl_read(hardware, pd.d_result, resultcount * sizeof(result), h_result);

		// sort results by prime size
		if(resultcount > 1){
			qsort(h_result, resultcount, sizeof(result), resultcompare);
		}

		if(boinc_is_standalone()) msg_out("Verifying %u results on the CPU\n", resultcount);

		FILE *resfile = NULL;
		uint32_t composite = 0, written = 0;
		__uint128_t prev_p = 0;
		uint32_t kinds = 0;		// result kinds of prev_p: 1 Wieferich, 2 Wall-Sun-Sun (and its type 3 self check failure)
		for(uint32_t i=0; i<resultcount; ++i){

			const __uint128_t p = ((__uint128_t)h_result[i].hi  << 64) | ((__uint128_t)h_result[i].mid << 32) | (__uint128_t)h_result[i].lo;
			const char *pstr = uint128_to_str(p, buf);
			const int32_t type = h_result[i].type;
			const int64_t special = h_result[i].special;

			// Check the record before using it: a GPU fault or a bug could give any p
			if(p < st.pmin || p >= st.p || !(p & 1)){
				fprintf(stderr,"Error: invalid result from the GPU (p outside the range searched or even): %s (a GPU error or a program bug)\n", pstr);
				printf("Error: invalid result from the GPU (p outside the range searched or even): %s (a GPU error or a program bug)\n", pstr);
				exit(EXIT_FAILURE);
			}

			// each p is tested once: at most one Wieferich and one Wall-Sun-Sun record (sorted by p)
			if(p != prev_p){ prev_p = p; kinds = 0; }
			const uint32_t kind = (type == 2 || type == 3) ? 2U : 1U;
			if(kinds & kind){
				fprintf(stderr,"Error: invalid result from the GPU (a second %s record for p %s, a GPU error or a program bug)\n", (kind == 2) ? "Wall-Sun-Sun" : "Wieferich", pstr);
				printf("Error: invalid result from the GPU (a second %s record for p %s, a GPU error or a program bug)\n", (kind == 2) ? "Wall-Sun-Sun" : "Wieferich", pstr);
				exit(EXIT_FAILURE);
			}
			kinds |= kind;

			// composite PRPs are not results
			if( !pari_is_prime_u128(p) ){
				++composite;
				continue;
			}

			if(type == 3){
				// if prime and result has type = 3, there is a fault in the gpu test
				printf("Error: GPU Wall-Sun-Sun result verification failed for p %s\n", pstr);
				fprintf(stderr, "Error: GPU Wall-Sun-Sun result verification failed for p %s\n", pstr);
				exit(EXIT_FAILURE);
			}

			const char *bad = verify_result(p, type, special, st.threshold);
			if(bad){
				fprintf(stderr,"Error: invalid result from the GPU (%s): p %s type %d quot %" PRId64 "\n", bad, pstr, type, special);
				printf("Error: invalid result from the GPU (%s): p %s type %d quot %" PRId64 "\n", bad, pstr, type, special);
				exit(EXIT_FAILURE);
			}

			// initial threshold is based on pmax.  use the actual scaled threshold for this p.
			if( !result_within_scaled_threshold(sd, p, special) ){
				msg("Skipping p %s: quotient %" PRId64 " exceeds the threshold %" PRIu64 "\n", pstr, special, scaled_threshold(p));
				continue;
			}

			st.resultcount++;
			++written;

			// write results to file
			if(resfile == NULL){
				resfile = my_fopen(sd.result_file,"a");
				if( resfile == NULL ){
					fprintf(stderr,"Error: cannot open %s\n",sd.result_file);
					printf("Error: cannot open %s\n",sd.result_file);
					exit(EXIT_FAILURE);
				}
			}

			char line[160];
			format_result_line(line, sizeof(line), p, type, special);
			if( fprintf( resfile, "%s\n", line ) < 0 ){
				fprintf(stderr,"Error: cannot write to %s\n",sd.result_file);
				printf("Error: cannot write to %s\n",sd.result_file);
				exit(EXIT_FAILURE);
			}
		}

		// fclose flushes the buffered result lines: a failure means they may not be in the file, and the
		// count already includes them, so stop before checkpoint() records them as written.
		// The lines are synced to the disk first: the checkpoint written next counts them.
		if(resfile != NULL && !sync_and_close_file(resfile)){
			fprintf(stderr,"Error: cannot write to %s\n",sd.result_file);
			printf("Error: cannot write to %s\n",sd.result_file);
			exit(EXIT_FAILURE);
		}
		free(h_result);

		if(composite) msg("Skipped %u results of composite probable primes\n", composite);
		msg_err("Checked %u GPU results: %u written, %u of composite PRPs\n", resultcount, written, composite);
	}

	checkpoint(st, sd);
}

void setupSearch(workStatus & st, searchData & sd){

	char buf[40], buff2[40];

	if(!st.pmin || !st.pmax){
		printf("Error: -p and -P are required (use -h for help)\n");
		fprintf(stderr, "Error: -p and -P are required\n");
		exit(EXIT_FAILURE);
	}

	if(st.pmin >= st.pmax){
		printf("Error: -p must be less than -P (use -h for help)\n");
		fprintf(stderr, "Error: -p must be less than -P\n");
		exit(EXIT_FAILURE);
	}

	if(!sd.test)
	{
		if(st.pmin <= UINT64_MAX)
		{
			if( !sd.static_threshold )
			{
				st.threshold = 1000;
				sd.static_threshold = true;
			}
			else if( sd.static_threshold && st.threshold > 1000 )
			{
				st.threshold = 1000;
				msg("Note: threshold set to 1000 (pmin < 2^64)\n");
			}
		}
		else
		{
			if( !sd.static_threshold )
				st.threshold = scaled_threshold(st.pmax);
		}
	}

	// part of the checkpoint identity: -t 2000 and the automatic threshold 2000 (scaled from 1000 at
	// 2^64) give the same st.threshold but write different results
	st.scaled = (!sd.test && !sd.static_threshold) ? 1 : 0;

	st.p = st.pmin;

	msg("\nSearch\n");
	msg("  p range            %s to %s (P exclusive)\n", uint128_to_str(st.pmin, buf), uint128_to_str(st.pmax, buff2));
	msg("  Threshold          %" PRIu64 "%s\n", st.threshold, (sd.static_threshold || sd.test) ? "" : " (scaled with p)");
	msg("  Result file        %s\n", sd.result_file);
}

// the checksum line of the result file: the 96-bit checksum in hex
static void checksum_line(char *line, size_t size, const workStatus &st){
	snprintf(line, size, "%08x%08x%08x", st.checksum.hi, st.checksum.mid, st.checksum.lo);
}

// Writes the end of the result file: "no results" if there are none, then the checksum line.
// Safe to run again: a resumed run that finds the work unit complete calls it too (the program may
// have stopped between the last checkpoint and this), and it writes nothing that the file already
// ends with.
void finalizeResults( workStatus & st, searchData & sd ){

	char line[256];
	char last[256] = "";
	uint64_t lc = 0;
	FILE * resfile;

	char ckline[32];
	checksum_line(ckline, sizeof(ckline), st);

	// count the lines and keep the last one
	resfile = my_fopen(sd.result_file,"r");
	if(resfile == NULL && st.resultcount){
		fprintf(stderr,"Error: cannot open %s\n",sd.result_file);
		printf("Error: cannot open %s\n",sd.result_file);
		exit(EXIT_FAILURE);
	}
	if(resfile != NULL){
		while(fgets(line, sizeof(line), resfile) != NULL) {
			++lc;
			line[strcspn(line, "\r\n")] = 0;
			strcpy(last, line);
		}
		const bool read_error = ferror(resfile);	// fgets returns NULL at the end and on an error
		fclose(resfile);
		if(read_error){
			fprintf(stderr,"Error: cannot read %s\n",sd.result_file);
			printf("Error: cannot read %s\n",sd.result_file);
			exit(EXIT_FAILURE);
		}
	}

	if(strcmp(last, ckline) == 0) return;		// already finalized
	const bool need_no_results = !st.resultcount && strcmp(last, "no results") != 0;

	if(st.resultcount){
		// check result file has at least as many lines as the result count
		if(lc < st.resultcount){
			fprintf(stderr,"Error: %s has fewer results than the checkpoint records\n",sd.result_file);
			printf("Error: %s has fewer results than the checkpoint records\n",sd.result_file);
			exit(EXIT_FAILURE);
		}
	}

	resfile = my_fopen(sd.result_file,"a");
	if(resfile == NULL){
		fprintf(stderr,"Error: cannot open %s\n",sd.result_file);
		printf("Error: cannot open %s\n",sd.result_file);
		exit(EXIT_FAILURE);
	}

	// the last line is the checksum, so two results for the same work unit can be compared directly
	if(need_no_results){
		if( fprintf( resfile, "no results\n" ) < 0 ){
			fprintf(stderr,"Error: cannot write to %s\n",sd.result_file);
			printf("Error: cannot write to %s\n",sd.result_file);
			exit(EXIT_FAILURE);
		}
	}
	if( fprintf( resfile, "%s\n", ckline ) < 0 ){
		fprintf(stderr,"Error: cannot write to %s\n",sd.result_file);
		printf("Error: cannot write to %s\n",sd.result_file);
		exit(EXIT_FAILURE);
	}
	// fclose flushes the "no results" and checksum lines: a failure means the result file may be incomplete
	if( !sync_and_close_file(resfile) ){
		fprintf(stderr,"Error: cannot write to %s\n",sd.result_file);
		printf("Error: cannot write to %s\n",sd.result_file);
		exit(EXIT_FAILURE);
	}
}

// p of a result line ("<p> is a ..."), or false if the line does not start with a number below 2^96
static bool parse_result_p(const char *line, __uint128_t *p, const char **rest){
	if(*line < '0' || *line > '9') return false;
	__uint128_t v = 0;
	const __uint128_t lim = (__uint128_t)1 << 96;
	while(*line >= '0' && *line <= '9'){
		v = v * 10 + (unsigned)(*line++ - '0');
		if(v >= lim) return false;
	}
	*p = v;
	*rest = line;
	return true;
}

// Cut the result file to its first 'size' bytes, in place, and sync it to the disk.  The lines kept
// are not rewritten, so an interruption (BOINC stopping the task, a crash) cannot lose them.
static void truncate_result_file(const searchData &sd, uint64_t size){
	FILE *f = my_fopen(sd.result_file, "r+b");
	bool ok = (f != NULL);
	if(ok){
#ifdef _WIN32
		ok = _chsize_s(_fileno(f), (__int64)size) == 0;
#else
		ok = ftruncate(fileno(f), (off_t)size) == 0;
#endif
		// synced to the disk before the search goes on: the lines it finds again are appended after this
		if(!sync_and_close_file(f)) ok = false;
	}
	if(!ok){
		fprintf(stderr,"Error: cannot write to %s\n",sd.result_file);
		printf("Error: cannot write to %s\n",sd.result_file);
		exit(EXIT_FAILURE);
	}
}

// Resume: check the result file against the checkpoint.  Runs for every resumed checkpoint, also one
// of a complete work unit, before anything is written.
void read_results_file_check(searchData &sd, workStatus &st){

	FILE *fp = my_fopen(sd.result_file, "rb");		// binary: the offsets below are byte counts
	if (fp == NULL) {
		if(!st.resultcount && st.p < st.pmax) return;		// nothing written yet
		fprintf(stderr,"Error: cannot open %s\n",sd.result_file);
		printf("Error: cannot open %s\n",sd.result_file);
		exit(EXIT_FAILURE);
	}

	// The first st.resultcount lines are the results up to the checkpoint.  Each must be a line as
	// getResults writes it, for a prime p in [pmin, st.p), in order of p, at most one Wieferich and one
	// Wall-Sun-Sun line per p, and the CPU must compute the same result.
	char line[512];
	uint64_t line_number = 0;
	uint64_t results_end = 0;	// byte offset after the last checkpointed result line
	__uint128_t prev_p = 0;
	uint32_t kinds = 0;		// result kinds of prev_p so far: 1 Wieferich, 2 Wall-Sun-Sun

	while(line_number < st.resultcount && fgets(line, sizeof(line), fp) != NULL) {
		line_number++;

		__uint128_t p = 0;
		const char *rest = NULL;
		const char *bad = NULL;
		const size_t len = strlen(line);
		if(!len || line[len-1] != '\n' || !parse_result_p(line, &p, &rest)) bad = "not a result line";
		else if(p < st.pmin || p >= st.p) bad = "p outside the range searched before the checkpoint";
		else if(!(p & 1) || p < prev_p) bad = "p is even or out of order";
		else{
			// the kind of result, then the CPU's result for it must give exactly this line
			const bool wss = (strncmp(rest, " is a WallSunSun ", 17) == 0);
			const bool wief = (strncmp(rest, " is a Wieferich ", 16) == 0);
			if(p != prev_p) kinds = 0;
			const uint32_t kind = wss ? 2U : 1U;
			if(!wss && !wief) bad = "not a result line";
			else if(kinds & kind) bad = "a second result of the same kind for this p";
			else if(!pari_is_prime_u128(p)) bad = "p is composite";
			else{
				int64_t quot;
				int32_t type;
				bool pass;
				if(wss){
					wallsunsun_cpu_result_t r;
					gmp_wallsunsun_fibonacci128(p, &r, st.threshold);
					pass = r.fibonacci_pass && r.special;	// quot is 0 without a special instance
					quot = r.quot;
					type = 2;
				}
				else{
					wieferich_cpu_result_t r;
					gmp_wieferich_euler128(p, &r, st.threshold);
					pass = r.euler_pass && r.special;
					quot = r.quot;
					type = r.jacobi;
				}
				char expect[160];
				format_result_line(expect, sizeof(expect), p, type, quot);
				char got[512];
				strcpy(got, line);
				got[strcspn(got, "\r\n")] = 0;
				if(!pass || strcmp(got, expect) != 0 || !result_within_scaled_threshold(sd, p, quot))
					bad = "the CPU computes a different result";
			}
		}
		if(bad){
			fclose(fp);
			const char *nl = (len && line[len-1] == '\n') ? "" : "\n";
			fprintf(stderr, "Error: invalid result on line %" PRIu64 " of the result file (%s): %s%s", line_number, bad, line, nl);
			printf("Error: invalid result on line %" PRIu64 " of the result file (%s): %s%s", line_number, bad, line, nl);
			exit(EXIT_FAILURE);
		}
		prev_p = p;
		kinds |= (strncmp(rest, " is a WallSunSun ", 17) == 0) ? 2U : 1U;
		results_end += len;
	}

	if(ferror(fp)){		// fgets returns NULL at the end and on an error
		fclose(fp);
		fprintf(stderr,"Error: cannot read %s\n",sd.result_file);
		printf("Error: cannot read %s\n",sd.result_file);
		exit(EXIT_FAILURE);
	}
	if(line_number < st.resultcount){
		fclose(fp);
		fprintf(stderr,"Error: %s has fewer results than the checkpoint records\n",sd.result_file);
		printf("Error: %s has fewer results than the checkpoint records\n",sd.result_file);
		exit(EXIT_FAILURE);
	}

	// What follows the checkpointed results.  For a running work unit, result lines written after the
	// checkpoint (the program stopped between writing results and writing the checkpoint): they are
	// removed, and the search from the checkpoint finds and writes them again, so the result file, the
	// result count and the checksum stay in step.  For a complete work unit the only valid lines are
	// the ones finalizeResults writes, "no results" (if there are none) and then the checksum: those
	// are kept, anything else (a partly written last line) is removed and finalizeResults writes them.
	bool keep_tail = true;
	if(st.p == st.pmax){
		char ckline[32];
		checksum_line(ckline, sizeof(ckline), st);
		int expect = st.resultcount ? 1 : 0;		// 0: "no results" or the end, 1: the checksum or the end, 2: the end
		while(keep_tail && fgets(line, sizeof(line), fp) != NULL){
			const size_t len = strlen(line);
			if(!len || line[len-1] != '\n'){ keep_tail = false; break; }	// partly written line
			line[strcspn(line, "\r\n")] = 0;
			if(expect == 0 && strcmp(line, "no results") == 0) expect = 1;
			else if(expect == 1 && strcmp(line, ckline) == 0) expect = 2;
			else keep_tail = false;
		}
	}
	else{
		keep_tail = (fgets(line, sizeof(line), fp) == NULL);
	}
	if(ferror(fp)){
		fclose(fp);
		fprintf(stderr,"Error: cannot read %s\n",sd.result_file);
		printf("Error: cannot read %s\n",sd.result_file);
		exit(EXIT_FAILURE);
	}
	fclose(fp);

	if(!keep_tail){
		truncate_result_file(sd, results_end);
		msg("Removed the lines after the checkpointed results from %s\n", sd.result_file);
	}

	if(line_number) msg("Checked %" PRIu64 " results in %s\n", line_number, sd.result_file);
}

// largest range of one segment: offsets from the segment start are 32-bit (getsegprimes, wieferich)
#define MAX_RANGE ((uint64_t)(0xFFFFFFFFULL / BITMAP_RANGE) * BITMAP_RANGE)

/*
	Buchstab's function: among numbers near x = y^u, the fraction with no prime factor up to y is
	omega(u) / ln(y).  omega(u) = 1/u for 1 <= u <= 2 (the primes), (1 + ln(u-1))/u for 2 <= u <= 3.  Above
	3 it oscillates towards e^-gamma = 0.5615, never above its maximum 0.567143 at u = 2.763 (returned
	there as a safe bound; candidate_fraction keeps u <= 3 for every p < 2^96).
	It gives the counts of the self test to 0.01%: 2.5444% of 2^96-1e10..2^96 (u = 3), 2.2879% near 2^65 (u = 2.03).
*/
static double buchstab_omega(double u){
	if(u <= 1.0) return 1.0;
	if(u <= 2.0) return 1.0 / u;
	if(u <= 3.0) return (1.0 + log(u - 1.0)) / u;
	return 0.567144;
}

/*
	Largest fraction of a segment's range that survives the sieve anywhere in [pmin, pmax): the
	sieve depth at P is min(sieve_limit, sqrt(P)) (below 2^64 each segment sieves to sqrt of its end,
	which leaves at most the primes, 1/ln P, the u = 2 case).  The depth is taken as sieve_limit + 1:
	no prime lies between them, and with sieve_limit = 2^32 - 1 this gives u = 3 exactly at 2^96, so u
	never goes past 3.  Sampled at 513 points (log scale), 1% margin.  Below 2^40 the asymptotic counts
	are less exact and the primes themselves are a large part of the candidates: 20% above Mertens'
	estimate at the shallowest sieve, twice that below 2^32.
*/
static double candidate_fraction(const workStatus &st, const searchData &sd){
	if(st.pmin < ((__uint128_t)1 << 40)){
		uint32_t lmin = sieve_isqrt(st.pmin);
		if(lmin > sd.sieve_limit) lmin = sd.sieve_limit;
		if(lmin < 65536) lmin = 65536;
		double frac = 1.2 * 0.561459483566885 / log((double)lmin);
		if(st.pmin < UINT_MAX) frac *= 2;
		return frac;
	}
	const double lo = log((double)st.pmin), hi = log((double)st.pmax);
	const double lmax = log((double)sd.sieve_limit + 1.0);		// primes <= sieve_limit = primes < sieve_limit + 1
	double fmax = 0;
	for(int i = 0; i <= 512; ++i){
		const double lp = lo + (hi - lo) * i / 512.0;
		const double ll = (lp * 0.5 < lmax) ? lp * 0.5 : lmax;		// ln of the sieve depth at P
		const double f = buchstab_omega(lp / ll) / ll;
		if(f > fmax) fmax = f;
	}
	return 1.01 * fmax;
}

// candidate array slots for n expected candidates: a statistical margin (6 standard deviations) and 4096
static uint32_t candidate_slots(double n){
	const double slots = n + 6.0 * sqrt(n) + 4096.0;
	return (slots > 4294967295.0) ? 0xFFFFFFFFU : (uint32_t)slots;
}

// GPU memory besides the per-segment arrays: the sieve prime table, the result array and 64 MiB for the rest
static double fixed_bytes(const searchData &sd){
	return (double)sd.nsp * sizeof(cl_uint) + (double)sd.numresults * sizeof(result) + 64.0 * 1048576;
}

/*
	Largest range the device's memory allows, below MAX_RANGE.  Per segment the candidate array (4 bytes
	per slot), the PRP array for wallsunsun (64 bytes per slot, one allocation) and the large prime bit
	array (1 bit per odd number, one allocation).  The total is kept under 80% of the global memory with
	fixed_bytes().
*/
static uint64_t max_range(const searchData &sd, const char **limit = NULL){
	double r = (double)MAX_RANGE;
	const char *why = "32-bit offsets";
	const double by_bits = (double)sd.maxalloc * 16.0;					// d_bits
	if(by_bits < r){ r = by_bits; why = "largest allocation, sieve bits"; }
	const double by_total = (0.8 * (double)sd.global_mem - fixed_bytes(sd) - (double)sd.psize * 68.0) * 16.0;
	if(sd.global_mem && by_total < r){ r = by_total; why = "80% of global memory"; }
	if(limit) *limit = why;
	uint64_t ri = (r < (double)BITMAP_RANGE) ? BITMAP_RANGE : (uint64_t)r;
	ri = (ri / BITMAP_RANGE) * BITMAP_RANGE;
	return (ri > MAX_RANGE) ? MAX_RANGE : ri;
}

// expected fraction of the numbers near P left by the sieve (no margin), see buchstab_omega()
static double fraction_at(const searchData &sd, double P){
	const double lp = log((P > 11.0) ? P : 11.0);
	const double lmax = log((double)sd.sieve_limit + 1.0);
	const double ll = (lp * 0.5 < lmax) ? lp * 0.5 : lmax;		// ln of the sieve depth at P
	return buchstab_omega(lp / ll) / ll;
}

/*
	Segment size: about range_primes candidates (PRIMES_PER_CU per compute unit) per segment, each kernel
	launched once per segment.  The range for that many candidates at p, from the expected fraction at the
	segment's start, is recomputed for every segment, rounded up to whole blocks (BITMAP_RANGE) and limited
	to range_max.  Below 2^64 the fraction (1/ln P, the primes) falls with p, so the expected count is
	largest at the segment's start.  The self test sets a fixed range instead.
*/
static uint64_t segment_range(const searchData &sd, __uint128_t p){
	if(sd.test_range) return sd.test_range;
	const double r = (double)sd.range_primes / fraction_at(sd, (double)p);
	uint64_t ri = (r >= (double)sd.range_max) ? sd.range_max : (uint64_t)r;
	ri = (ri + BITMAP_RANGE - 1) / BITMAP_RANGE * BITMAP_RANGE;
	if(ri > sd.range_max) ri = sd.range_max;
	return ri;
}

/*
	The per-segment arrays.  The candidate array holds range_primes candidates plus 5% (estimate error and
	variation) and the candidates of the rounding up to whole blocks, at the largest fraction in the p range
	(cand_frac); the bit array the largest segment range, at the smallest fraction in the p range (sampled
	at 513 points, log scale, 1% margin).  With a fixed range (self test) the array is sized for that range
	at the largest fraction.

	range_primes starts at PRIMES_PER_CU per compute unit and is lowered (by a quarter at a time) while the
	PRP array, psize * 64 bytes in one allocation, is over the device's largest allocation, or the
	per-segment arrays with fixed_bytes() are over 80% of the global memory (a target: at the smallest size,
	4096 candidates, the search goes on whatever the memory).  cand_limit names the limit.
*/
static void size_segments(const workStatus &st, searchData &sd){
	sd.cand_limit = NULL;
	if(sd.test_range){
		sd.range_primes = 0;
		sd.psize = candidate_slots((double)sd.test_range * sd.cand_frac);
		sd.range_max = sd.test_range;
	}
	else{
		const double lo = log((double)st.pmin), hi = log((double)st.pmax);
		double fmin = 1.0;
		for(int i = 0; i <= 512; ++i){
			const double f = fraction_at(sd, exp(lo + (hi - lo) * i / 512.0));
			if(f < fmin) fmin = f;
		}
		sd.range_primes = sd.computeunits * PRIMES_PER_CU;
		while(true){
			sd.psize = candidate_slots(1.05 * (double)sd.range_primes + (double)BITMAP_RANGE * sd.cand_frac);
			const double r = (double)sd.range_primes / (0.99 * fmin) + BITMAP_RANGE;
			sd.range_max = (r >= (double)MAX_RANGE) ? MAX_RANGE : ((uint64_t)r / BITMAP_RANGE) * BITMAP_RANGE;

			const bool by_alloc = (double)sd.psize * sizeof(cl_uint16) > (double)sd.maxalloc;
			const bool by_total = sd.global_mem &&
				fixed_bytes(sd) + (double)sd.psize * 68.0 + (double)sd.range_max / 16.0 > 0.8 * (double)sd.global_mem;
			if(!by_alloc && !by_total) break;
			// the smallest size: the search goes on, its allocations may still succeed above the 80% target
			// (a soft limit), or one fails with its name
			if(sd.range_primes <= TEST_LS * 16) break;
			sd.cand_limit = by_alloc ? "largest allocation, PRP array" : "80% of global memory";
			sd.range_primes -= sd.range_primes / 4;
		}
	}
	const uint64_t rmax = max_range(sd);
	if(sd.range_max > rmax) sd.range_max = rmax;
	if(sd.test_range && sd.test_range > sd.range_max){
		fprintf(stderr, "Error: segment range %" PRIu64 " over the device's limit %" PRIu64 "\n", sd.test_range, sd.range_max);
		printf("Error: segment range %" PRIu64 " over the device's limit %" PRIu64 "\n", sd.test_range, sd.range_max);
		exit(EXIT_FAILURE);
	}
}

// GPU memory of the per-segment arrays in MB (10^6 bytes): candidate offsets, PRP array, sieve bits
static double segment_mb(const searchData &sd){
	return ((double)sd.psize * (sizeof(cl_uint) + 16 * sizeof(cl_uint)) + (double)(sd.range_max / 16)) / 1e6;
}

// the per-segment arrays and the kernel arguments that depend on their size (size_segments() first)
void resize(progData & pd, workStatus & st, searchData & sd, oclDevice hardware){

	// setup global sizes (sievelarge and getsegprimes: per segment)
	ocl_set_global( pd.wieferich, sd.psize );
	ocl_set_global( pd.wallsunsun, sd.psize );

	ocl_free(pd.d_offset);
	pd.d_offset = ocl_alloc(hardware, sd.psize*sizeof(cl_uint), CL_MEM_READ_WRITE, "d_offset");
	ocl_free(pd.d_prime);
	pd.d_prime = ocl_alloc(hardware, sd.psize*sizeof(cl_uint16), CL_MEM_READ_WRITE, "d_prime");

	// large sieve prime bits, one bit per odd number of the largest segment, cleared by getsegprimes after use
	{
		const size_t bits_bytes = (size_t)(sd.range_max / BITMAP_RANGE) * BITMAP_WORDS * sizeof(cl_uint);
		ocl_free(pd.d_bits);
		pd.d_bits = ocl_alloc(hardware, bits_bytes, CL_MEM_READ_WRITE, "d_bits");
		// OpenCL 1.1 has no clEnqueueFillBuffer
		void *zero = calloc(bits_bytes, 1);
		if( zero == NULL ){
			fprintf(stderr,"Error: out of memory (d_bits zero)\n");
			printf("Error: out of memory (d_bits zero)\n");
			exit(EXIT_FAILURE);
		}
		ocl_write(hardware, pd.d_bits, bits_bytes, zero);
		free(zero);
	}

	// set static kernel args (the segment's bits, sievelarge argument 1, per segment)
	ocl_arg(pd.sievelarge, 4, pd.d_sp);
	ocl_arg(pd.sievelarge, 5, pd.d_j0);
	ocl_arg(pd.sievelarge, 6, pd.d_bits);

	ocl_arg(pd.getsegprimes, 3, sd.psize);
	ocl_arg(pd.getsegprimes, 4, pd.d_sp);
	ocl_arg(pd.getsegprimes, 5, pd.d_j0);
	ocl_arg(pd.getsegprimes, 6, pd.d_bits);
	ocl_arg(pd.getsegprimes, 7, pd.d_primecount);
	ocl_arg(pd.getsegprimes, 8, pd.d_offset);

	ocl_arg(pd.wieferich, 1, pd.d_offset);
	ocl_arg(pd.wieferich, 2, pd.d_result);
	ocl_arg(pd.wieferich, 3, pd.d_primecount);
	ocl_arg(pd.wieferich, 4, pd.d_cksum);
	ocl_arg(pd.wieferich, 5, pd.d_total_pcnt);
	ocl_arg(pd.wieferich, 6, pd.d_prime);
	ocl_arg(pd.wieferich, 7, sd.psize);

	ocl_arg(pd.wallsunsun, 1, pd.d_result);
	ocl_arg(pd.wallsunsun, 2, pd.d_primecount);
	ocl_arg(pd.wallsunsun, 3, pd.d_cksum);
	ocl_arg(pd.wallsunsun, 4, pd.d_total_pcnt);
	ocl_arg(pd.wallsunsun, 5, pd.d_prime);
}

// The sieve depth for a search ending at pmax: sqrt(pmax - 1), at most 2^32 - 1.  Always this depth, never
// lowered for a device with a small allocation limit: a shallower sieve lets more composites reach the PRP test,
// and a base-2 pseudoprime among them would change the checksum.  A number n of the range is a candidate iff it
// has no prime factor q <= this with q < n (the self test's CPU reference uses the same rule).
static uint32_t sieve_limit_for(__uint128_t pmax){
	return sieve_isqrt(pmax - 1);
}

// sieve prime table: primes 61 <= p <= sieve_limit as uint p, 61..113 from g_table_small,
// then the ones from 127, generated by primesieve on 1 thread (sieve_primes.h) and written to the
// GPU in chunks.  The generation is checked (sieve_primes.h), and with all the primes below 2^32 the
// table must have its known count, sum and order.  The message gives the generation time.
static void build_sieve_table(progData & pd, workStatus & st, searchData & sd, oclDevice hardware, const char *sieve_std){
	sd.sieve_limit = sieve_limit_for(st.pmax);
	const uint64_t alloc_n = TABLE_SMALL + sieve_count_bound(sd.sieve_limit);
	if(alloc_n * sizeof(cl_uint) > sd.maxalloc){
		const double need = alloc_n * sizeof(cl_uint) / 1048576.0, have = sd.maxalloc / 1048576.0;
		fprintf(stderr, "Error: the sieve prime table (primes to %u) needs %.0f MiB in one allocation, the device allows %.0f MiB\n",
			sd.sieve_limit, need, have);
		printf( "Error: the sieve prime table (primes to %u) needs %.0f MiB in one allocation, the device allows %.0f MiB\n",
			sd.sieve_limit, need, have);
		exit(EXIT_FAILURE);
	}

	ocl_free(pd.d_sp);
	pd.d_sp = ocl_alloc(hardware, alloc_n * sizeof(cl_uint), CL_MEM_READ_ONLY, "d_sp");

	// 61..113: always in the table, below 2^64 a segment's sieve skips them until p^2 (like any sieve prime)
	cl_uint small[TABLE_SMALL];
	for(int i = 0; i < TABLE_SMALL; ++i) small[i] = g_table_small[i];
	ocl_write_at(hardware, pd.d_sp, 0, sizeof(small), small);

	uint64_t written = TABLE_SMALL;
	uint32_t nmed = TABLE_SMALL;		// all below SIEVE_MEDIUM
	sieve_stats sps;			// primesieve's time (without the check and the GPU writes), the check
	const uint64_t nsp = sieve_make_primes(sd.sieve_limit, (size_t)1 << 22,
		[&](const uint32_t *chunk, size_t count){
			if(written + count > alloc_n){
				fprintf(stderr, "Error: sieve prime table overflow\n");
				printf( "Error: sieve prime table overflow\n" );
				exit(EXIT_FAILURE);
			}
			for(size_t i = 0; i < count; ++i) if(chunk[i] < SIEVE_MEDIUM) ++nmed;
			ocl_write_at(hardware, pd.d_sp, written * sizeof(cl_uint), count * sizeof(cl_uint), chunk);
			written += count;
		}, g_sp_seg_hi, g_sp_seg_count, &sps);
	if(!sps.ok){
		fprintf(stderr, "Error: the sieve primes to %u failed their check: %" PRIu64 " primes, sum %" PRIu64 ", weighted sum %" PRIu64 ", last %u%s\n",
			sd.sieve_limit, sps.count, sps.sum, sps.wsum, sps.last, sps.full ? " (not the known values of the primes from 127 to 2^32)" : " (not ascending, or the count is wrong)");
		printf( "Error: the sieve primes to %u failed their check: %" PRIu64 " primes, sum %" PRIu64 ", weighted sum %" PRIu64 ", last %u%s\n",
			sd.sieve_limit, sps.count, sps.sum, sps.wsum, sps.last, sps.full ? " (not the known values of the primes from 127 to 2^32)" : " (not ascending, or the count is wrong)");
		exit(EXIT_FAILURE);
	}
	sd.nsp = TABLE_SMALL + (uint32_t)nsp;
	sd.nmed = nmed;

	ocl_free(pd.d_j0);
	pd.d_j0 = ocl_alloc(hardware, (size_t)(sd.nmed ? sd.nmed : 1) * sizeof(cl_uint), CL_MEM_READ_WRITE, "d_j0");

	msg("  Sieve primes       up to %u: %u primes (%u in local memory), %.0f MB, generated in %.2f s\n",
		sd.sieve_limit, sd.nsp, sd.nmed, (double)sd.nsp * sizeof(cl_uint) / 1e6, sps.gen_sec);
	// "-cl-std=CL3.0" -> "OpenCL C 3.0"
	msg("  Sieve kernels      OpenCL C %s\n", sieve_std + 10);
}

/*
	The search setup for st (p range and threshold) and sd: the kernels (the threshold is compiled into them),
	the sieve prime table (primes up to sqrt(pmax - 1), at most 2^32 - 1), the buffers and the segment size.
	search_range() can then search any range within [st.pmin, st.pmax), as many as needed (the self test's
	known special instances); cleanup() frees it all.
*/
static void search_setup( progData & pd, workStatus & st, searchData & sd, oclDevice hardware ){

	// result array: at most half of it is used between checkpoints (a checkpoint is forced at half),
	// and never more than the largest allocation.  Compiled into the kernels as NUMRESULTS.
	if( (uint64_t)sd.numresults * sizeof(result) > sd.maxalloc ){
		sd.numresults = (uint32_t)(sd.maxalloc / sizeof(result));
	}

	// bake constants into kernel source
	char cldef[256];
	snprintf(cldef, sizeof(cldef), "-DBITMAP_WORDS=%d -DSPECIAL_THRESHOLD=%" PRIu64 "UL -DNOASM=%u -DNUMRESULTS=%u",
		BITMAP_WORDS, st.threshold, sd.disable_nv_asm, sd.numresults);

	msg("\nSetup\n");

	// build kernels
	pd.clearn = ocl_build(hardware, "clearn", NULL, clearn_cl);
	pd.clearresult = ocl_build(hardware, "clearresult", cldef, common_cl, clearresult_cl);
	pd.wieferich = ocl_build(hardware, "wieferich", cldef, common_cl, wieferich_cl);
	pd.wallsunsun = ocl_build(hardware, "wallsunsun", cldef, common_cl, wallsunsun_cl);

	// OpenCL C version for getsegprimes.cl: the newest the device supports, for built-in popcount (1.2)
	// and ctz (2.0, 3.0).  The kernel has bit-trick versions for OpenCL C 1.1.
	// An OpenCL 3.0 device (CL_DEVICE_VERSION "OpenCL 3.0 ...") always compiles OpenCL C 3.0, but its
	// CL_DEVICE_OPENCL_C_VERSION (deprecated in 3.0) reports the newest version with no optional
	// features, OpenCL C 1.2 on NVIDIA.  So 3.0 comes from the device version, older ones from the
	// OpenCL C version (a 2.x device reports OpenCL C 2.0 there).
	const char *sieve_std = "-cl-std=CL1.1";
	{
		char ver[128] = {0};
		int dev_major = 1, dev_minor = 1;
		if(clGetDeviceInfo(hardware.device, CL_DEVICE_VERSION, sizeof(ver) - 1, ver, NULL) == CL_SUCCESS){
			sscanf(ver, "OpenCL %d.%d", &dev_major, &dev_minor);
		}
		memset(ver, 0, sizeof(ver));
		int c_major = 1, c_minor = 1;
		if(clGetDeviceInfo(hardware.device, CL_DEVICE_OPENCL_C_VERSION, sizeof(ver) - 1, ver, NULL) == CL_SUCCESS){
			sscanf(ver, "OpenCL C %d.%d", &c_major, &c_minor);
		}
		if(dev_major >= 3 || c_major >= 3) sieve_std = "-cl-std=CL3.0";
		else if(c_major == 2) sieve_std = "-cl-std=CL2.0";
		else if(c_major == 1 && c_minor >= 2) sieve_std = "-cl-std=CL1.2";
	}
	char sievedef[320];
	snprintf(sievedef, sizeof(sievedef), "%s %s", cldef, sieve_std);
	// both sieve kernels from one build of getsegprimes.cl
	pd.getsegprimes = ocl_build(hardware, "getsegprimes", sievedef, common_cl, getsegprimes_cl);
	pd.sievelarge = ocl_kernel(hardware, pd.getsegprimes, "sievelarge");

	// kernels have __attribute__ ((reqd_work_group_size(256, 1, 1))); CL_KERNEL_WORK_GROUP_SIZE (the
	// largest size the kernel allows) can report another value, the launches use 256
	if(pd.getsegprimes.local_size != SIEVE_LS){
		pd.getsegprimes.local_size = SIEVE_LS;
		msg_err("Note: getsegprimes local size set to %d\n", SIEVE_LS);
	}
	if(pd.wieferich.local_size != TEST_LS){
		pd.wieferich.local_size = TEST_LS;
		msg_err("Note: wieferich local size set to %d\n", TEST_LS);
	}
	if(pd.wallsunsun.local_size != TEST_LS){
		pd.wallsunsun.local_size = TEST_LS;
		msg_err("Note: wallsunsun local size set to %d\n", TEST_LS);
	}

	build_sieve_table(pd, st, sd, hardware, sieve_std);

	// Allocate mem
	pd.d_result = ocl_alloc(hardware, (size_t)sd.numresults*sizeof(result), CL_MEM_READ_WRITE, "d_result");
	pd.d_primecount = ocl_alloc(hardware, PRIMECOUNT_WORDS*sizeof(cl_uint), CL_MEM_READ_WRITE, "d_primecount");
	pd.d_total_pcnt = ocl_alloc(hardware, 2*sizeof(cl_ulong), CL_MEM_READ_WRITE, "d_total_pcnt");

	// setup clearn kernel
	ocl_set_global( pd.clearn, 64 );
	ocl_arg(pd.clearn, 0, pd.d_primecount);

	// segment size: the candidate fraction (sieve depth and p range), PRIMES_PER_CU candidates per compute unit
	sd.cand_frac = candidate_fraction(st, sd);
	size_segments(st, sd);

	// the checksum since the last checkpoint: one 96-bit value, each test kernel work-group adds its
	// sum with three global atomics (atomic_add96 in common.cl), independent of the work size
	pd.d_cksum = ocl_alloc(hardware, sizeof(cl_uint96_t), CL_MEM_READ_WRITE, "d_cksum");
	ocl_set_global( pd.clearresult, 1 );
	ocl_arg(pd.clearresult, 0, pd.d_primecount);
	ocl_arg(pd.clearresult, 1, pd.d_total_pcnt);
	ocl_arg(pd.clearresult, 2, pd.d_cksum);

	resize(pd, st, sd, hardware);
	msg("  Candidates         %.3f%% of the range (largest in the p range, with margin)\n", 100.0 * sd.cand_frac);
	if(sd.test_range)
		msg("  Segment            range %" PRIu64 " (fixed), %.0f MB\n", sd.test_range, segment_mb(sd));
	else
		msg("  Segment            %u candidates (%u per compute unit%s%s), %.0f MB\n",
			sd.range_primes, sd.range_primes / sd.computeunits, sd.cand_limit ? ", limited by " : "", sd.cand_limit ? sd.cand_limit : "",
			segment_mb(sd));
	msg("  Kernel queue       about %.1f s of GPU work queued, at most %d segments\n", QUEUE_SECONDS, QUEUE_MAX);

	// initialization: from the start of main() (BOINC and OpenCL setup, kernel builds, sieve primes,
	// buffers) to the end of the setup
	const auto setup_end = std::chrono::steady_clock::now();
	{
		const double init_sec = std::chrono::duration<double>(setup_end - sd.program_start).count();
		msg("  Initialization     %.3f s\n", init_sec);
		msg_out("\n");
	}
}

/*
	Search st.p to st.pmax with the setup of search_setup(), adding to st (counts, checksum, results) and
	the result file, then write the end of the result file.
*/
static void search_range( progData & pd, workStatus & st, searchData & sd, oclDevice hardware ){

	// status/fraction done and checkpoint intervals, on a monotonic clock
	auto boinc_last = std::chrono::steady_clock::now();
	auto ckpt_last = boinc_last;

	// the start of the search, for its time
	const auto total_start_time = std::chrono::steady_clock::now();

	const double irsize = 1.0 / (double)(st.pmax-st.pmin);
	statusState status = { std::chrono::steady_clock::now(), st.p, 0.0 };

	/*
		Kernel queue.  Each kernel runs once per segment.  Segments are queued in batches: after the first
		segment of a batch a command with an event is queued, and once the batch holds queue_target
		segments the CPU sleep-waits on that event.  About queue_target - 1 segments (QUEUE_SECONDS of GPU
		work) then stay queued, so the GPU never runs dry and the CPU does not spin.  queue_target adapts
		to the measured segment time: between the previous batch's first segment completing and this
		one's, the GPU ran exactly the previous batch's segments.

		The batch command is a non-blocking read of the GPU counters when results can be frequent, and a
		marker otherwise, because a read event can cause high CPU usage on Windows.  The choice is made once
		for the whole run, from -p and the threshold: a read when pmin is below 2^32, or when the threshold
		is so large for pmin that more than one result per 2^24 candidates is expected ((4T+2)/pmin, both
		tests: a quotient is within the threshold T with probability (2T+1)/p for each test, and the rate
		only falls as p grows, T being fixed for the run).  Production runs from 2^64 with the automatic
		threshold (T = 1000 * pmax / 2^64) expect about one result per 4.6*10^15 candidates and use markers;
		the self test's searches with a huge threshold use reads.  At the limit, one result per 2^24
		candidates, a GPU sieving 10^9 candidates per second finds about 3600 results a minute, under 1% of
		the half of the result array the one-minute checkpoint has to stay within.

		The counters read with the event guard the arrays: a checkpoint is forced once the result array
		is half full, and a segment's candidate count above the candidate array (word 1, the largest since
		the checkpoint) stops the program.  The other half of the result array is for the segments that can
		finish after a read showed at most half: the rest of that batch, already queued, and the next batch
		up to its wait, whose read forces the checkpoint.  So queue_target is also limited by the average
		results per segment since the checkpoint.  That is an estimate, not a bound (more results per
		segment than before, or segments queued before results became frequent, can still fill the array):
		the kernels never write past the array, and a count above it stops the program with an error.
		With markers there is no counter read: the result array is only bounded by the one-minute
		checkpoint, and the candidate count is checked at each checkpoint (getResults).
	*/
	const uint32_t halfres = sd.numresults / 2;
	cl_uint h_count[PRIMECOUNT_WORDS] = {0};
	cl_event batch_event = NULL;
	bool batch_pending = false;			// event of the current batch not yet waited on
	const bool batch_has_read = st.pmin < ((__uint128_t)1 << 32)
		|| ((((__uint128_t)st.threshold * 4 + 2) << 24) > st.pmin);
	uint32_t batch_segments = 0;			// segments queued in the current batch
	uint32_t prev_batch_segments = 0;		// size of the previous batch
	uint64_t batch_total_segments = 0;		// sum of the sizes of the batches waited on, for the average
	uint64_t batch_count = 0;			// number of batches waited on
	uint32_t queue_target = 2;			// batch size, start small until a segment has been timed
	bool batch_timing_valid = false;		// last_batch_done is from a continuously busy GPU
	std::chrono::steady_clock::time_point last_batch_done;
	uint64_t seg_count = 0;
	double range_total = 0;
	uint32_t ckpt_segments = 0;			// segments queued since the last checkpoint
	uint32_t read_segments = 0;			// ckpt_segments when the current batch's counter read was queued
	sd.search_checkpoints = 0;

	ocl_run(hardware, pd.clearresult);

	// main search loop
	while(st.p < st.pmax){

		// starting p must be odd
		if((st.p & 1) == 0) st.p++;

		// segment length for about range_primes candidates at this p
		const uint64_t range = segment_range(sd, st.p);
		__uint128_t stop = st.p + range;
		if(stop > st.pmax) stop = st.pmax;

		cl_uint96_t kernel_start = u128_to_u96_wrap(st.p);
		uint32_t max_offset = (uint32_t)(stop - st.p);
		const uint32_t nblocks = (uint32_t)(range / BITMAP_RANGE);
		// sieve primes needed for this segment: p^2 < stop.  Above 2^64 all of them.
		uint32_t nsieve = sd.nsp;
		if(stop <= ((__uint128_t)1 << 64)){
			const uint32_t c = TABLE_SMALL + sieve_count_le(g_sp_seg_hi, g_sp_seg_count, sieve_isqrt(stop - 1));
			if(c < nsieve) nsieve = c;
		}
		uint32_t nmed = (sd.nmed < nsieve) ? sd.nmed : nsieve;
		ocl_arg(pd.sievelarge, 0, kernel_start);
		ocl_arg(pd.sievelarge, 1, nblocks * BITMAP_BITS);
		ocl_arg(pd.sievelarge, 2, nsieve);
		ocl_arg(pd.sievelarge, 3, nmed);
		ocl_set_global( pd.sievelarge, nsieve );
		ocl_arg(pd.getsegprimes, 0, kernel_start);
		ocl_arg(pd.getsegprimes, 1, max_offset);
		ocl_arg(pd.getsegprimes, 2, nmed);
		ocl_set_global( pd.getsegprimes, (uint64_t)nblocks * SIEVE_LS );	// every block: it clears the bits sievelarge set
		ocl_arg(pd.wieferich, 0, kernel_start);
		ocl_arg(pd.wallsunsun, 0, kernel_start);

		// the segment: clear the candidate counter, sieve, test
		ocl_run(hardware, pd.clearn);
		if(nsieve) ocl_run(hardware, pd.sievelarge);
		ocl_run(hardware, pd.getsegprimes);
		ocl_run(hardware, pd.wieferich);
		ocl_run(hardware, pd.wallsunsun);

		st.p = stop;
		++seg_count;
		++ckpt_segments;
		range_total += (double)range;

		// first segment of a batch: queue the event the CPU will wait on, a counter read or a marker
		if(!batch_pending){
			if(batch_has_read)
				batch_event = ocl_read_event(hardware, pd.d_primecount, sizeof(h_count), h_count);
			else
				batch_event = ocl_marker_event(hardware);
			batch_pending = true;
			batch_segments = 0;
			read_segments = ckpt_segments;
		}
		++batch_segments;

		// limit the kernel queue: sleep until the first segment of this batch is done
		bool results_half_full = false;
		if(batch_segments >= queue_target){
			waitOnEvent(hardware, batch_event);
			batch_pending = false;
			// h_count is only filled by a read: with markers it stays zero
			if(batch_has_read){
				check_candidate_overflow(sd, h_count[1]);
				results_half_full = (h_count[2] > halfres);
			}

			// size the next batch for QUEUE_SECONDS of GPU work
			const auto now = std::chrono::steady_clock::now();
			if(batch_timing_valid){
				const double batch_sec = std::chrono::duration<double>(now - last_batch_done).count();
				const double seg_sec = batch_sec / prev_batch_segments;
				double target = (seg_sec > 0) ? QUEUE_SECONDS / seg_sec : QUEUE_MAX;
				if(target < 2) target = 2;			// keep at least one segment queued while waiting
				if(target > QUEUE_MAX) target = QUEUE_MAX;
				queue_target = (uint32_t)target;
			}
			// Results per segment since the checkpoint.  After this read (at most half full) the rest of this
			// batch, batch_segments - 1, is already queued, and the next batch can finish before its own read
			// is checked: their results should fit the other half.  Also (segs + 1) / 2, the limit when every
			// batch is the same size.  An estimate from the average: an overflow is still stopped by the host.
			if(batch_has_read && h_count[2] && read_segments){
				const double per_segment = (double)h_count[2] / (double)read_segments;
				const double segs = (double)(sd.numresults - halfres) / per_segment;	// segments the other half holds
				const double cap = std::min((segs + 1.0) / 2.0, segs - (double)(batch_segments - 1));
				if(cap < (double)queue_target) queue_target = (cap < 2.0) ? 2 : (uint32_t)cap;
			}
			last_batch_done = now;
			prev_batch_segments = batch_segments;
			batch_total_segments += batch_segments;
			++batch_count;
			batch_timing_valid = true;
		}

		const auto time_curr = std::chrono::steady_clock::now();
		// update BOINC fraction done every 2 sec
		if( time_curr - boinc_last >= std::chrono::seconds(2) ){
			double fd = (double)(st.p-st.pmin)*irsize;
			boinc_fraction_done(fd);
			print_status(st, status);
			boinc_last = time_curr;
		}

		// checkpoint every minute or when the result array is half full (half full is only known with counter reads)
		if( time_curr - ckpt_last >= std::chrono::seconds(60) || results_half_full ){
			++sd.search_checkpoints;
			if(results_half_full) msg_err("Checkpoint forced: %u results, the result array is half full\n", h_count[2]);
			if(batch_pending){
				waitOnEvent(hardware, batch_event);
				batch_pending = false;
			}
			sleepCPU(hardware);
			boinc_begin_critical_section();
			getResults(pd, st, sd, hardware);
			boinc_end_critical_section();
			ocl_run(hardware, pd.clearresult);
			ckpt_last = std::chrono::steady_clock::now();	// after verifying the results, which can take seconds
			batch_timing_valid = false;	// the queue was drained, restart the timing
			ckpt_segments = 0;
		}
	}

	if(batch_pending){
		waitOnEvent(hardware, batch_event);
		batch_pending = false;
	}
	sleepCPU(hardware);

	boinc_begin_critical_section();
	st.p = st.pmax;
	boinc_fraction_done(1.0);
	getResults(pd, st, sd, hardware);
	finalizeResults(st,sd);
	boinc_end_critical_section();

	// average kernel queue batch size (segments queued per CPU sleep-wait)
	const double avg_batch = batch_count ? (double)batch_total_segments / (double)batch_count : 0.0;
	// search time: from the first segment to the last results written (this run only when resumed)
	const double search_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - total_start_time).count();

	msg("\nResults\n");
	msg("  Results            %" PRIu64 "\n", st.resultcount);
	msg("  Candidates sieved  %" PRIu64 "\n", st.sieved);
	msg("  Probable primes    %" PRIu64 "\n", st.primecount);
	msg_out("  Checksum           %08x%08x%08x\n", st.checksum.hi, st.checksum.mid, st.checksum.lo);	// stdout only
	msg("  Search time        %.3f s\n", search_sec);
	msg("  Segments           %" PRIu64 ", average range %.0f\n", seg_count, seg_count ? range_total / seg_count : 0.0);
	msg("  Average batch      %.1f segments (%" PRIu64 " batches)\n", avg_batch, batch_count);
	msg("Search complete\n");
}

void cl_ww( oclDevice hardware, workStatus & st, searchData & sd ){

	progData pd = {};

	if(sd.result_file == NULL){
		sd.result_file = sd.test ? TEST_RESULT_FILE : "results-WW.txt";
	}

	// The result file is emptied when a run starts and the checkpoint files are overwritten, so the
	// result file may not be a checkpoint file.
	for(int i = 0; i < 2; ++i){
		if(same_file(sd.result_file, state_file_name(sd, i == 0))){
			fprintf(stderr, "Error: the result file (-r) is a checkpoint file\n");
			printf("Error: the result file (-r) is a checkpoint file\n");
			exit(EXIT_FAILURE);
		}
	}

	// setup kernel parameters
	setupSearch(st,sd);

	// checkpoint identity: program version
	st.version = CHECKPOINT_VERSION;

	// resume from checkpoint or start new search.  Only host data is needed, so this runs before the
	// kernels are compiled and the sieve primes are made: a complete work unit finishes without them.
	// The self test starts every search from the beginning, except its resume test, which resumes
	// from a checkpoint like a normal run.
	sd.test_resumed_p = 0;
	if( sd.test && !sd.test_resume ){
		// clear result file
		FILE * temp_file = my_fopen(sd.result_file,"w");
		if (temp_file == NULL){
			fprintf(stderr,"Error: cannot open %s\n",sd.result_file);
			printf("Error: cannot open %s\n",sd.result_file);
			exit(EXIT_FAILURE);
		}
		fclose(temp_file);
	}
	else{
		// Resume from checkpoint if there is one
		if( read_state( st, sd ) ){
			char buf[40];
			msg("Resuming at p = %s\n", uint128_to_str(st.p, buf));
			sd.test_resumed_p = st.p;

			// check the result file against the checkpoint, also for a complete work unit, before its
			// last lines are written
			read_results_file_check(sd, st);

			//trying to resume a finished workunit: make sure the result file has its last lines
			//(the program may have stopped after the last checkpoint, before finalizeResults)
			if( st.p == st.pmax ){
				finalizeResults(st, sd);
				msg("\nThe work unit is already complete\n");
				msg("  Results            %" PRIu64 "\n", st.resultcount);
				msg("  Probable primes    %" PRIu64 "\n", st.primecount);
				msg_out("  Checksum           %08x%08x%08x\n", st.checksum.hi, st.checksum.mid, st.checksum.lo);	// stdout only
				boinc_finish(EXIT_SUCCESS);
			}
		}
		// starting from beginning
		else{
			// clear result file
			FILE * temp_file = my_fopen(sd.result_file,"w");
			if (temp_file == NULL){
				fprintf(stderr,"Error: cannot open %s\n",sd.result_file);
				printf("Error: cannot open %s\n",sd.result_file);
				exit(EXIT_FAILURE);
			}
			fclose(temp_file);

			// setup boinc trickle up... trickle 1 day after starting.
			st.last_trickle = (uint64_t)time(NULL);
		}
	}

	search_setup(pd, st, sd, hardware);
	search_range(pd, st, sd, hardware);

	// cleanup
	cleanup(pd, sd, st);
}

void reset_st(workStatus & st){
	memset(&st, 0, sizeof(st));
}

#include "selftest.h"
