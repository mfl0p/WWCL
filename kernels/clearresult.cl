/*

	clearresult.cl - Bryan Little July 2026
	
	clear prime counters and checksum

*/

__kernel void clearresult(__global uint *g_primecount, __global ulong *g_total_pcnt, __global uint *g_cksum)
{
	if(!get_global_id(0))
	{
		g_primecount[1] = 0;		// largest segment candidate count
		g_primecount[2] = 0;		// # of results
		g_total_pcnt[0] = 0;		// total sieved candidate count since checkpoint
		g_total_pcnt[1] = 0;		// total prp count since checkpoint
		g_cksum[0] = 0;			// 96-bit checksum since checkpoint
		g_cksum[1] = 0;
		g_cksum[2] = 0;
	}
}
