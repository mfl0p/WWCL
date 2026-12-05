# WWCL

WWCL by Bryan Little

A BOINC OpenCL Wieferich and Wall-Sun-Sun prime search program.

## Requirements

* OpenCL v1.1 
* 64 bit operating system
* GPU memory for the sieve prime table: 0.81GB when P >= 2^64, in one allocation.  The program stops with an
  error if the device's max allocation is too small for the table
* GPU memory for the per-segment arrays: about 70 bytes per candidate, 787 MiB with 65536 candidates per
  compute unit on 170 compute units, the PRP array (64 bytes per candidate) in one allocation.  On a smaller
  device the candidates per segment are lowered to fit

## How it works

1. Search parameters are given on the command line.
2. A small group of candidates are generated on the GPU with a segmented sieve of Eratosthenes (kernels/getsegprimes.cl)
   using the primes below 2^32, or up to sqrt(P) when that is smaller.
   * At startup the host makes the sieve primes 61 <= p <= min(2^32 - 1, sqrt(P - 1)) and copies them to a global memory
     table of uint p, about 203 million primes (0.81GB) for 2^32.  Neighbouring work-items read neighbouring
     entries, so the reads coalesce.  P mod p takes two 64-bit modulos for any 96-bit P (32 bits at a time).
   * sievelarge, one work-item per sieve prime, finds the prime's first odd multiple in the segment.  Medium primes
     (below 524288) store it for getsegprimes, larger ones set their bits in a global bit array with atomic_or
     (one bit per odd number of the segment).
   * getsegprimes, one work-group of 256 per block of 131072 odd numbers in a 16KB local memory bit array, loads and
     clears the block's global bits, presieves the odd primes 3..59 (#define list of literal primes), crosses off the
     medium primes 61..524287 with local atomics, and writes the candidate offsets (one global atomic per work-group).
   * The split (presieve 3..59, medium below 524288) was the fastest of a benchmark of presieve counts from 3..31
     to 3..283 and medium limits from 2^14 to 2^21 on an RTX 5090.
   * After sieving, about 2.25% of the range remains near 2^64 (the primes), 2.29% near 2^65 and 2.54% near 2^96.
     Below 2^64 the sieve primes themselves are kept, so the search can start at 11.
3. The group of candidates are tested with a combined Euler-Jacobi base 2 PRP test, Wieferich test, and Wall-Sun-Sun test,
   mod p^2 in p-radix Montgomery form (a residue x*R mod p^2 as two 96-bit digits r0 + p*r1, 0 <= r0, r1 < p,
   R = 2^96, kernels/common.cl).
   Every result the GPU reports is checked on the CPU before it is written: p must be in the range searched,
   with at most one Wieferich and one Wall-Sun-Sun record, p must be prime (PARI; a result from a
   composite PRP is dropped) and GMP must compute the same quotient.  PRPs without a result
   are not checked for primality: the PRP count and the checksum are over the Euler-Jacobi PRPs.
   The Wall-Sun-Sun test computes F_{p-(p/5)} mod p^2 from a Lucas ladder (L_k, L_{k+1}), one square and one
   multiply per bit, then F_n = (2 L_{n+1} - L_n) / 5 with one multiply by the plain p-radix digits of
   5^-1 mod p^2.
4. Repeat #2-3 until checkpoint. Gather and verify results from GPU. Report any results in the result file.
5. When search range is complete and there are no results "no results" will be printed in the result file.
6. A checksum will be printed at the end of the result file. It can be used to compare results in a BOINC quorum.

### Segment size and kernel queue

Segment size: each segment holds about 65536 candidates per compute unit (PRIMES_PER_CU in cl_ww.h),
and each kernel is launched once per segment.  The range for that many candidates is recomputed for
every segment from the expected fraction at its start (the omega(u)/ln L estimate below, without margin),
rounded up to whole blocks of 262144 numbers.  Below 2^64 the fraction (1/ln P, the primes) falls with p,
so the expected count is largest at the segment's start; above 2^64 it changes little.  The sieve
bit array is sized for the largest segment range in [pmin, pmax) (the smallest fraction, sampled at 513
points, plus 1%), limited to 4294705152 (32-bit offsets) and by the device memory (the bit array within
the largest allocation, all the per-segment arrays within 80% of the global memory).  The candidates per
segment are lowered, a quarter at a time, while the PRP array (64 bytes per candidate, one allocation)
is over the largest allocation or the per-segment arrays are over 80% of the global memory (a target:
at the smallest size, 4096 candidates, the search goes on).  sievelarge has a large fixed cost per
segment: it visits every sieve prime the segment needs once, all 203 million above 2^64 (below 2^64
only those up to the square root of the segment's end), whatever the segment's range.

Kernel queue: each segment is five commands in one in-order OpenCL queue: clearn, sievelarge,
getsegprimes, wieferich and wallsunsun.  Segments are queued in batches.  After the first segment of a
batch a non-blocking read of the GPU counters is queued with an event, and once the batch holds
queue_target segments the host sleep-waits on that event (polling it every millisecond and sleeping in
between), so about queue_target - 1 segments, 0.1 second of GPU work and at least one segment, stay
queued: the GPU does not run dry and a GPU run costs almost no CPU time.  queue_target starts at 2 and
adapts to the measured segment time: between the previous batch's first segment completing and this
batch's first, the GPU ran exactly the previous batch's segments, so their host time gives the time per
segment (2 to 1000 segments per batch).

The results, counters and the checksum stay on the GPU between checkpoints.  The checksum is one 96-bit
value: each wieferich and wallsunsun work-group adds its sum with three global atomic adds, one per
32-bit word, the carry of each from the value its atomic returned (atomic_add96 in common.cl).

Candidate array: the sieve leaves omega(u)/ln L of a range, L = min(2^32, sqrt(P)) the sieve depth,
u = ln P / ln L and omega Buchstab's function (1/u for u <= 2, (1 + ln(u-1))/u up to 3, at most 0.5672).
That gives the self test counts to 0.01% (2.5444% near 2^96, 2.2879% near 2^65, 2.2543% below 2^64).
The array holds the segment's candidates plus 5%, the candidates of the rounding up to a whole block at
the largest fraction in the p range (that fraction plus 1%; below 2^40 20% above Mertens' estimate at the
shallowest sieve, doubled below 2^32), 6 standard deviations and 4096.  With a fixed range (self test) it
holds that range at the largest fraction instead.  The kernels never write past it; an overflow is still
detected: wieferich keeps the largest candidate count of a segment since the checkpoint in GPU counter 1,
and a count above the array stops the program with an error, at the next batch wait or checkpoint.

The counters read with each batch also guard the result array: results found since the last
checkpoint stay on the GPU, and when more than half of the array (500,000 of its 1,000,000 results, or
less if the device's largest allocation is smaller) is used a checkpoint is made at once.  The other half
is for the segments that can finish after a read that showed at most half (the rest of that batch and
the next batch), so queue_target is also limited by the average results per segment since the
checkpoint.  That makes an overflow unlikely when a search has many results, but it is an estimate, not
a guarantee; at the usual thresholds results are rare and the limit has no effect.  The kernels never
write past the array, and the host stops the program with an error if the count is above it.

A checkpoint is made every minute, or when the result array is half full.  The host waits for every segment queued, reads the results and the checksum from the GPU,
verifies the results on the CPU (PARI primality, GMP quotients), writes them to the result file and the
checkpoint file, and queues clearresult to reset the GPU counters.  The batch timing then starts over.  At
the end of the range the queue is drained the same way for the last results.

The status line (standalone runs on a terminal) and BOINC's fraction done are updated every 2 seconds
from the host's p, the end of the last segment queued, about 0.1 second of GPU work ahead of the GPU.
The status line shows the percentage done, p, the rate and the time left, fitted to the console width.

### Segment and queue output

At setup, for example on a GPU with 170 compute units from 2^80 to 2^80 + 1e13:

    Candidates         2.560% of the range (largest in the p range, with margin)
    Segment            11141120 candidates (65536 per compute unit), range 439615488 at the start, up to 444071936, candidate array 11729510, 787 MiB
    Kernel queue       about 0.1 s of GPU work queued

The segment range at the start and the largest one (the size of the sieve bit array; when a device limit
sets it, the limit is named: 32-bit offsets, largest allocation or 80% of global memory).  When the device's
memory lowers the candidates per segment, the limit is named after the count per compute unit.  MiB is the
per-segment arrays (candidate offsets, PRP array, sieve bits).  The self test's fixed ranges show as
"range N (fixed)".

At the end, with the results, for the same example (the batch size depends on the GPU's segment time):

    Segments           22748, average range 439615488
    Average batch      2.0 segments (11374 batches)

The average batch is the segments queued per host wait, about 0.1 s of GPU work over the GPU time of a
segment, and at least 2.

### Result file and checkpoints

Each result line is one of

    <p> is a Wieferich prime
    <p> is a Wieferich special instance (<jacobi> <quotient> p)
    <p> is a WallSunSun prime
    <p> is a WallSunSun special instance (+0 <quotient> p)

in order of p.  For a Wieferich result, 2^((p-1)/2) = jacobi + quotient*p (mod p^2) with jacobi = (2/p)
(the half-exponent Wieferich quotient; the Fermat quotient (2^(p-1) - 1)/p is 2*jacobi*quotient mod p).
For a Wall-Sun-Sun result, F(p - (p/5)) = quotient*p (mod p^2).  The quotient is the signed residue
mod p nearest 0, and a result is written when its absolute value is at most the threshold; 0 is a
Wieferich or Wall-Sun-Sun prime.

The threshold: with -t n it is n for every p (at most 1000 when pmin < 2^64).  Without -t it is 1000 when
pmin < 2^64, for the whole work unit even if pmax is above 2^64, and when pmin >= 2^64 it grows with p,
round(1000 p / 2^64): the GPU reports quotients within the value at pmax, and a result is written only if
its quotient is within the value at its own p.  The last lines are "no results" (if there are none) and the 96-bit checksum in hex
(24 digits), so two results for the same work unit can be compared directly.

The result file and the checkpoint are written to the disk itself (fsync), the results before the
checkpoint that counts them, and the two checkpoint files (stateA.ckp and stateB.ckp) are written in
turn, so an interruption at any moment leaves a usable checkpoint and its result lines.

A checkpoint is only used by the same program version (CHECKPOINT_VERSION in cl_ww.h, increased
whenever the checkpoint layout, the search or the checksum definition changes) and for the same work
unit (-p, -P, the threshold, and whether it is the automatic one scaled with p).  It must not be damaged (a sum of its fields), its position must be in
the p range, its result count at most two per probable prime, and its probable primes at most its
candidates.  Otherwise it is reported and not
used, and the work unit starts again.

Resuming keeps the checksum and the result file in step.  Each of the checkpointed result lines is
checked before the search goes on: it must be exactly the line the program writes, for an odd p in the
range searched before the checkpoint, in order of p, at most one Wieferich and one Wall-Sun-Sun line per p,
p must be prime (PARI) and the CPU must compute the same quotient (GMP).  Result lines written after the last checkpoint (the program stopped before
writing it) are removed from the result file and found again.  They are removed by cutting the file in
place after the last checkpointed result (synced to the disk), so the checkpointed lines are never
rewritten and an interruption cannot lose them.  A resumed run that finds the work unit already complete checks its
result file the same way, keeps a valid "no results" line and checksum line, and writes them if they
are missing (or replaces a partly written one), without compiling the kernels or making the sieve
primes.

### Self test

-s runs 20 searches (selftest.h) and checks what each one produces: the candidates left by the sieve,
the base-2 Euler-Jacobi PRPs, the 96-bit checksum and the result count, and (for the 16 searches with a
CPU reference) the result lines of the result file one by one.  For the 2^40 search it also checks that
a checkpoint came before the end, so the results and checksum were gathered in two parts or more.  The checksum is the sum mod 2^96 of the
Wieferich and Wall-Sun-Sun quotient digits of every PRP, so it is an aggregate check of every PRP's
tests, not only of the few that are results.  The self test uses fixed thresholds and writes no
checkpoints: the automatic threshold and checkpoint recovery are not part of it.

For 16 searches (15 ranges) the expected values come from an independent CPU computation, made at the
start of the test:

* a sieve of Eratosthenes over each range with the GPU's rule (an odd n is a candidate iff it has no
  prime factor q <= the sieve limit with q < n), with the same sieve primes;
* GMP for every candidate: Euler-Jacobi base 2, the Wieferich digit mod p^2, and F(p - (5/p)) mod p^2
  by the doubling formulas, a different method from the kernel's Lucas ladder (gmp_verifyprime.cpp);
* PARI for the primality of the candidates with a result, and the result lines as getResults writes them.

| Search | What it covers |
|---|---|
| 11 to 4e6, threshold 0 | known answers: the Wieferich primes 1093 and 3511, and nothing else |
| 11 to 3e6, segments of 2^18 | p among the sieve primes, many segments |
| 2^32 -+ 4e6, automatic and 3*2^18 segments | the sieve prime and 32-bit p boundary, two segmentations |
| 2^40 to 2^40 + 1.2e7, threshold 2^40 | every PRP gives two results (866156): a checkpoint forced by a half full result array (or the one-minute checkpoint on a slow GPU), checked: the results and checksum are gathered in two parts or more |
| 2^52 - 6e6 to 2^52 - 1 | odd pmax |
| 2^64 - 8e6 to 2^64; 2^64 -+ 4e6 in 5*2^18 segments; 2^64 to 2^64 + 8e6 | below 2^64 the candidates are the primes, the boundary inside segments |
| 2^65, 2^72, 2^80 (7*2^18 segments), 2^96 - 6e6 to 2^96 - 1 | composite candidates (all factors above 2^32), large p, even pmin |
| 2^88 + 9.42e8, 6e6 numbers, threshold 2^62 | a result at 2^88: 309485009821345069670602421, Wieferich quotient -1690200188011438094 |
| 2^70 + 1 to 2^70 + 2001 | tiny range |
| 2^90 + 1134370800, 400 numbers, threshold 2^63 - 1 | tiny range with a result at 2^90: 1237940039285380276033495187, quotient +5560558297219850949 (above 2^62) |

The results at 2^88 and 2^90 were found by a CPU search (a quotient within 2^62 or 2^63 comes once per
about 2^24 or 2^25 primes there, counting either of a prime's two quotients, so a short range has one only where it is chosen) and checked with
Python's pow and Miller-Rabin.  Above about 2^92 such a search is too long for the CPU; the 2^96 range
has no result and is checked by its counts and checksum.

The other 4 are long ranges (1e10 numbers, too long for the CPU) checked against stored values of a verified
run: 2^96-1e10 to 2^96-1, 2^65+3.12e12 to 2^65+3.13e12, 1e10 below 2^64, and 11 to 1e10 (whose
candidates are the 455052507 primes from 11 to 1e10, a known count).

The CPU part takes about 40 s with 2 threads (less with more cores).  The test prints a PASS/FAIL
line per search with its counts; a failure shows what differs, the values got and expected, and the
first differing result lines.  It exits with an error if any test failed.  It writes and removes
wwcl_selftest_results.txt in the working directory, and writes no checkpoint files, so it never touches
a work unit's.

The CPU reference itself is checked by emu/build_selftest_ref_test.sh: for 10 ranges from 11 to 2^96 it
finds the known answers, and in 9 of them (all but the 4e6 range, too many candidates for the emulated
kernels) its candidates through the kernels run on the CPU (emu) give the same PRPs, checksum and result
lines, the two special instances above included.  Its candidate counts can be compared with the sieve
kernels on the CPU by running emu/test_sieve_* on the same ranges.

## Running the program
```
Usage: wwcl -p <pmin> -P <pmax> [options]

  -p <pmin>   first p to test, at least 11
  -P <pmax>   end of the range, below 2^96 (the range is [pmin, pmax): pmax is not tested)
  -t <n>      use the static special instance threshold n instead of the automatic one
              at most 1000 when pmin < 2^64, at most 4294967296000 when pmin >= 2^64
  -r <file>   result file (default: results-WW.txt)
  -d          disable the NVIDIA PTX assembly
  -s          run the self test, 20 searches checked against a CPU computation or known values
  -h          print this help

-p and -P accept a decimal number or an exponent form with a whole-number mantissa,
such as 2e19 or 25e18 (not 2.5e19).

A missing or invalid value for -p, -P, -t or -r stops the program with an error.  An unknown
argument is reported with a warning and ignored (a BOINC client or app_info.xml can add its own,
such as --device N).

Program gets the OpenCL GPU device index from BOINC.  To run stand-alone, the program will
default to GPU 0 unless an init_data.xml is in the same directory with the format:

<app_init_data>
<gpu_type>NVIDIA</gpu_type>
<gpu_device_num>0</gpu_device_num>
</app_init_data>

or

<app_init_data>
<gpu_type>ATI</gpu_type>
<gpu_device_num>0</gpu_device_num>
</app_init_data>
```


