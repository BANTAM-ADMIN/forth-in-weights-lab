variable cnt
: divisors 0 cnt ! dup 1+ 1 do dup i u/mod drop 0= if 1 cnt +! then loop drop cnt @ ;
7560 divisors .
