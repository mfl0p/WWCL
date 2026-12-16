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

#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cinttypes>

#include "boinc_api.h"
#include "boinc_opencl.h"
#include "ocl.h"
#include "cl_ww.h"
#include "log.h"

void help()
{
	printf("\nUsage: wwcl -p <pmin> -P <pmax> [options]\n\n");
	printf("  -p <pmin>   first p to test, at least 11\n");
	printf("  -P <pmax>   end of the range, below 2^96 (the range is [pmin, pmax): pmax is not tested)\n");
	printf("  -t <n>      use the static special instance threshold n instead of the automatic one\n");
	printf("              at most 1000 when pmin < 2^64 (a larger value is lowered to 1000),\n");
	printf("              at most 4294967296000 when pmin >= 2^64\n");
	printf("  -r <file>   result file (default: results-WW.txt)\n");
	printf("  -d          disable the NVIDIA PTX assembly\n");
	printf("  -s          run the self test, 20 searches checked against a CPU computation or stored values,\n");
	printf("              a checkpoint resume, and searches around 378 known special instances\n");
	printf("  -h          print this help\n");
	printf("\n-p and -P accept a decimal number or an exponent form with a whole-number mantissa,\n");
	printf("such as 2e19 or 25e18 (not 2.5e19).\n");
	boinc_finish(EXIT_SUCCESS);
}


/* Parse uint128 with optional 'e' exponent, returns 0=ok, -1=invalid, -2=out of range.
	Accepts either a full decimal integer or mantissa*10^exponent form, for example:
	20000000000000000000
	2e19

	This does not use strtoull() for the mantissa, so values larger than UINT64_MAX
	are accepted as long as the final value fits in the supplied __uint128_t range. */
int parse_uint128(__uint128_t *result, const char *str,	__uint128_t lo, __uint128_t hi)
{
	if (!result || !str || !*str) return -1;

	const char *p = str;
	__uint128_t num = 0;

	if (*p < '0' || *p > '9') return -1;

	while (*p >= '0' && *p <= '9') {
		uint32_t digit = (uint32_t)(*p - '0');

		if (num > hi / 10 || (num == hi / 10 && (__uint128_t)digit > hi % 10))
			return -2;

		num = num * 10 + digit;
		p++;
	}

	if (*p == 'e' || *p == 'E') {
		p++;
		if (*p < '0' || *p > '9') return -1;

		uint64_t exp = 0;
		while (*p >= '0' && *p <= '9') {
			uint32_t digit = (uint32_t)(*p - '0');

			if (exp > UINT64_MAX / 10 || (exp == UINT64_MAX / 10 && digit > UINT64_MAX % 10))
				return -2;

			exp = exp * 10 + digit;
			p++;
		}

		if (*p != '\0') return -1;

		while (num != 0 && exp-- > 0) {
			if (num > hi / 10) return -2;
			num *= 10;
		}
	}
	else if (*p != '\0') {
		return -1; // invalid character
	}

	if (num < lo || num > hi) return -2;

	*result = num;
	return 0;
}

/* Parse uint64 with optional 'e' exponent, returns 0=ok, -1=invalid, -2=out of range */
int parse_uint64(uint64_t *result, const char *str, uint64_t lo, uint64_t hi)
{
	__uint128_t tmp;
	int status = parse_uint128(&tmp, str, (__uint128_t)lo, (__uint128_t)hi);
	if (status == 0) *result = (uint64_t)tmp;
	return status;
}

// stop on a bad command line: the message on stderr, and with the -h hint on stdout
static void arg_error(const char *what, const char *opt, const char *value)
{
	if (value) {
		fprintf(stderr, "Error: %s for %s: %s\n", what, opt, value);
		printf("Error: %s for %s: %s (use -h for help)\n", what, opt, value);
	} else {
		fprintf(stderr, "Error: %s for %s\n", what, opt);
		printf("Error: %s for %s (use -h for help)\n", what, opt);
	}
	exit(EXIT_FAILURE);
}

// the value after an option, or NULL if there is none (the end, or the next option)
static char *option_value(void)
{
	char *v = strtok(NULL, " \t");
	return (v && v[0] != '-') ? v : NULL;
}

/* Full command line parser from string */
void parse_cmdline_string(const char *cmdline, workStatus *st, searchData *sd)
{
	if (!cmdline || !st || !sd) return;

	const __uint128_t maxlo = ((__uint128_t)1 << 96)-3;
	const __uint128_t maxhi = ((__uint128_t)1 << 96)-1;

	char buf[8192];
	if (strlen(cmdline) >= sizeof(buf)) {
		fprintf(stderr, "Error: command line too long\n");
		printf("Error: command line too long\n");
		exit(EXIT_FAILURE);
	}
	strcpy(buf, cmdline);

	// An option that needs a value stops with an error if the value is missing or invalid.  Unknown
	// arguments only print a warning: a BOINC client or app_info.xml can add its own (such as
	// --device N, read by boinc_get_opencl_ids).
	char *token = strtok(buf, " \t");
	while (token) {
		if (strcmp(token, "-p") == 0 || strcmp(token, "-P") == 0) {
			const bool lo = (token[1] == 'p');
			char *v = strtok(NULL, " \t");
			if (!v) arg_error("missing value", lo ? "-p" : "-P", NULL);
			if (parse_uint128(lo ? &st->pmin : &st->pmax, v, lo ? (__uint128_t)11 : (__uint128_t)12, lo ? maxlo : maxhi) != 0)
				arg_error("invalid value", lo ? "-p" : "-P", v);
		}
		else if (strcmp(token, "-r") == 0) {
			char *v = option_value();
			if (!v) arg_error("missing file name", "-r", NULL);
			sd->result_file = strdup(v);
			if (!sd->result_file) {
				fprintf(stderr, "Error: out of memory (file name)\n");
				printf("Error: out of memory (file name)\n");
				exit(EXIT_FAILURE);
			}
		}
		else if (strcmp(token, "-t") == 0) {
			char *v = strtok(NULL, " \t");
			if (!v) arg_error("missing value", "-t", NULL);
			if (parse_uint64(&st->threshold, v, 0, 4294967296000ULL) != 0)
				arg_error("invalid value", "-t", v);
			sd->static_threshold = true;
		}
		else if (strcmp(token, "-s") == 0) {
			sd->test = true;
		}
		else if (strcmp(token, "-h") == 0) {
			help();
		}
		else if (strcmp(token, "-d") == 0) {
			sd->disable_nv_asm = 1;
		}
		else if (strcmp(token, "--device") == 0) {
			// BOINC's GPU number, read by boinc_get_opencl_ids.  The next token is only taken if it
			// is a number, so a missing number cannot swallow another option.
			char *v = strtok(NULL, " \t");
			uint64_t dev;
			if (!v || parse_uint64(&dev, v, 0, 0xFFFFFFFFULL) != 0) {
				fprintf(stderr, "Warning: --device without a device number\n");
				printf("Warning: --device without a device number\n");
				token = v;              // not consumed: parse it as the next argument
				continue;
			}
		}
		else {
			fprintf(stderr, "Warning: unknown argument ignored: %s\n", token);
			printf("Warning: unknown argument ignored: %s (use -h for help)\n", token);
		}
		token = strtok(NULL, " \t");
	}
}

/* Join argc/argv into a single string with spaces */
char* join_argv(int argc, char *argv[])
{
	if (argc <= 0) return NULL;

	// Estimate required buffer size
	size_t total = 1;
	for (int i = 1; i < argc; i++)
		total += strlen(argv[i]) + 1; // +1 for space or null terminator

	char *cmdline = (char *)malloc(total);
	if (!cmdline) return NULL;

	cmdline[0] = '\0';

	for (int i = 1; i < argc; i++) {
		strcat(cmdline, argv[i]);
		if (i < argc - 1) strcat(cmdline, " ");
	}

	return cmdline; // must free later
}

int main(int argc, char *argv[])
{
	// disable kernel cache.  compile every time, for testing.
	// linux
	// setenv("CUDA_CACHE_DISABLE", "1", 1);
	// windows
	// _putenv_s("CUDA_CACHE_DISABLE", "1");

	oclDevice hardware = {};
	searchData sd = {};
	sd.program_start = std::chrono::steady_clock::now();	// initialization time is measured from here
	workStatus st = {};

	sd.write_state_a_next = true;
	sd.static_threshold = false;
	sd.numresults = 1000000;

	// Initialize BOINC
	BOINC_OPTIONS options;
	boinc_options_defaults(options);
	options.normal_thread_priority = true;
	boinc_init_options(&options);

	msg("WWCL %s.%s by Bryan Little, an OpenCL Wieferich and Wall-Sun-Sun prime finder\n", VERSION_MAJOR, VERSION_MINOR);
	msg("Copyright (C) 2026 Bryan Little, GNU GPL v3+\n");
	msg("Built " __DATE__ " with GCC " __VERSION__ "\n");

	// command line, for diagnostics
	msg_err("Command line:");
	for (int i = 0; i < argc; i++)
		msg_err(" %s", argv[i]);
	msg_err("\n");

	char *cmdline = join_argv(argc, argv);
	if (!cmdline) {
		fprintf(stderr, "Error: out of memory (command line)\n");
		printf("Error: out of memory (command line)\n");
		return 1;
	}

	parse_cmdline_string(cmdline, &st, &sd);
	free(cmdline);

	cl_platform_id platform = 0;
	cl_device_id device = 0;
	cl_context ctx;
	cl_command_queue queue;
	cl_int err = 0;

	int retval = 0;
	retval = boinc_get_opencl_ids(argc, argv, 0, &device, &platform);
	if (retval) {
		if(boinc_is_standalone()){
			msg("No BOINC init_data.xml: using OpenCL device 0\n");

			ocl_check(clGetPlatformIDs(1, &platform, NULL), "clGetPlatformIDs");
			ocl_check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL), "clGetDeviceIDs (looking for an OpenCL GPU)");
		}
		else{
			fprintf(stderr, "Error: boinc_get_opencl_ids failed (%d)\n", retval );
			printf("Error: boinc_get_opencl_ids failed (%d)\n", retval );
			exit(EXIT_FAILURE);
		}
	}

	cl_context_properties cps[3] = { CL_CONTEXT_PLATFORM, (cl_context_properties)platform, 0 };

	ctx = clCreateContext(cps, 1, &device, NULL, NULL, &err);
	ocl_check(err, "clCreateContext");

	// one in-order queue (clCreateCommandQueue is deprecated from OpenCL 2.0, still there)
	queue = clCreateCommandQueue(ctx, device, 0, &err);
	ocl_check(err, "clCreateCommandQueue");

	hardware.platform = platform;
	hardware.device = device;
	hardware.queue = queue;
	hardware.context = ctx;

	char device_name[1024];
	char device_vend[1024];
	char device_driver[1024];
	char device_ver[128];
	cl_uint CUs;
	cl_ulong LMS = 0;
	cl_ulong global_mem = 0;
	cl_ulong max_alloc = 0;

	ocl_check(clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(device_name), &device_name, NULL), "clGetDeviceInfo (CL_DEVICE_NAME)");
	ocl_check(clGetDeviceInfo(device, CL_DEVICE_VENDOR, sizeof(device_vend), &device_vend, NULL), "clGetDeviceInfo (CL_DEVICE_VENDOR)");
	ocl_check(clGetDeviceInfo(device, CL_DRIVER_VERSION, sizeof(device_driver), &device_driver, NULL), "clGetDeviceInfo (CL_DRIVER_VERSION)");
	ocl_check(clGetDeviceInfo(device, CL_DEVICE_VERSION, sizeof(device_ver), &device_ver, NULL), "clGetDeviceInfo (CL_DEVICE_VERSION)");
	ocl_check(clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cl_uint), &CUs, NULL), "clGetDeviceInfo (CL_DEVICE_MAX_COMPUTE_UNITS)");
	ocl_check(clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(cl_ulong), &LMS, NULL), "clGetDeviceInfo (CL_DEVICE_LOCAL_MEM_SIZE)");
	ocl_check(clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(cl_ulong), &global_mem, NULL), "clGetDeviceInfo (CL_DEVICE_GLOBAL_MEM_SIZE)");
	ocl_check(clGetDeviceInfo(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(cl_ulong), &max_alloc, NULL), "clGetDeviceInfo (CL_DEVICE_MAX_MEM_ALLOC_SIZE)");
	sd.maxalloc = (uint64_t)max_alloc;
	sd.global_mem = (uint64_t)global_mem;

	msg("\nDevice\n");
	msg("  Name               %s\n", device_name);
	msg("  Vendor             %s\n", device_vend);
	msg("  Driver             %s\n", device_driver);
	msg("  OpenCL             %s\n", device_ver);
	msg("  Compute units      %u\n", CUs);
	msg("  Local memory       %u bytes\n", (uint32_t)LMS);
	msg("  Global memory      %" PRIu64 " MB\n", (uint64_t)global_mem >> 20);
	msg("  Largest allocation %" PRIu64 " MB\n", (uint64_t)max_alloc >> 20);

	// check vendor and normalize compute units: the segment size is PRIMES_PER_CU candidates per
	// (normalized) compute unit for the whole run.  The kernel queue depth adapts to the measured
	// segment time, so the segment size only has to be roughly right for the device.
	sd.computeunits = (uint32_t)CUs;
	char intel_s[] = "Intel";
	char arc_s[] = "Arc";
	char nvidia_s[] = "NVIDIA";

	if(strstr((char*)device_vend, (char*)nvidia_s) != NULL){
		if(sd.disable_nv_asm){
			msg("-d: NVIDIA PTX assembly disabled\n");
		}
	}
	// Intel
	else if( strstr((char*)device_vend, (char*)intel_s) != NULL ){
		if( strstr((char*)device_name, (char*)arc_s) != NULL ){
			sd.computeunits /= 10;
		}
		else{
			sd.computeunits /= 20;
			msg_err("Detected Intel integrated graphics\n");
		}
	}
	// AMD
	else{
		sd.computeunits /= 2;
	}

	if(!sd.computeunits) sd.computeunits++;

	// PARI for the primality checks of results, also on resume
	ww_pari_init();

	if(sd.test){
		run_test(hardware, st, sd);
	}
	else{
		cl_ww(hardware, st, sd);
	}

	ww_pari_close();

	ocl_release_device(hardware);

	boinc_finish(EXIT_SUCCESS);

	return 0;
}
