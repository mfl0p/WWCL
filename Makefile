# Copyright (C) 2026 Bryan Little
#
# This file is part of WWCL.
#
# WWCL is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# WWCL is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with WWCL.  If not, see <https://www.gnu.org/licenses/>.

CC = g++
LD = $(CC)

.SUFFIXES:
.SUFFIXES: .o .c .h .cl .cpp

VERSION_MAJOR := 1
VERSION_MINOR := 0
date := $(shell powershell.exe get-date -format FileDate)

APP = WWCL-win64-v$(VERSION_MAJOR).$(VERSION_MINOR)-$(date).exe

SRC = main.cpp cl_ww.cpp gmp_verifyprime.cpp cl_ww.h selftest.h selftest_known.h sieve_primes.h ocl.cpp ocl.h log.h kernels/clearresult.cl kernels/getsegprimes.cl kernels/clearn.cl kernels/wieferich.cl kernels/wallsunsun.cl kernels/common.cl
KERNEL_HEADERS = kernels/clearresult.h kernels/getsegprimes.h kernels/clearn.h kernels/wieferich.h kernels/wallsunsun.h kernels/common.h
OBJ = main.o gmp_verifyprime.o cl_ww.o ocl.o

LIBS = OpenCL.dll libgmpwin.a libpariwin.a

PRIMESIEVE_DIR = C:/mingwbuilds/primesieve
PRIMESIEVE_INC = -I$(PRIMESIEVE_DIR)/include
PRIMESIEVE_LIB = $(PRIMESIEVE_DIR)/libprimesieve.a

BOINC_DIR = C:/mingwbuilds/boinc
BOINC_INC = -I$(BOINC_DIR)/lib -I$(BOINC_DIR)/api -I$(BOINC_DIR) -I$(BOINC_DIR)/win_build
BOINC_LIB = -L$(BOINC_DIR)/lib -L$(BOINC_DIR)/api -L$(BOINC_DIR) -lboinc_opencl -lboinc_api -lboinc -lpthread

CFLAGS  = -std=gnu++17 -I . -I kernels -I C:\msys64\usr\bin\include\pari -O3 -m64 -Wall -DVERSION_MAJOR=\"$(VERSION_MAJOR)\" -DVERSION_MINOR=\"$(VERSION_MINOR)\"
LDFLAGS = $(CFLAGS) -lstdc++ -static

all : clean $(APP)

$(APP) : $(OBJ)
	$(LD) $(LDFLAGS) $^ $(LIBS) $(PRIMESIEVE_LIB) $(OCL_LIB) $(BOINC_LIB) -o $@

main.o : $(SRC)
	$(CC) $(CFLAGS) $(OCL_INC) $(BOINC_INC) -c -o $@ main.cpp

cl_ww.o : $(SRC) $(KERNEL_HEADERS)
	$(CC) $(CFLAGS) $(OCL_INC) $(BOINC_INC) $(PRIMESIEVE_INC) -c -o $@ cl_ww.cpp

gmp_verifyprime.o : $(SRC)
	$(CC) $(CFLAGS) $(OCL_INC) $(BOINC_INC) -c -o $@ gmp_verifyprime.cpp

ocl.o : $(SRC)
	$(CC) $(CFLAGS) $(OCL_INC) $(BOINC_INC) -c -o $@ ocl.cpp

.cl.h:
	perl cltoh.pl $< > $@

clean :
	del *.o
	del kernels\*.h
	del $(APP)

