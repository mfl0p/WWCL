/*

	clearn kernel

	Bryan Little April 2020

	Clears the segment's counters: [0] candidates (getsegprimes), [3] PRPs (wieferich).

*/


__kernel void clearn(__global uint *g_primecount)
{
	int gid = get_global_id(0);

	if(!gid)
	{
		g_primecount[0]=0;
		g_primecount[3]=0;
	}
}



