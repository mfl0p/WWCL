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

	clearn kernel

	Bryan Little 2026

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



