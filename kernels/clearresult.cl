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
