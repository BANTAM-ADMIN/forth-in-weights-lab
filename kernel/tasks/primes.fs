variable flag
: prime? 1 flag ! dup 2 ?do dup i u/mod drop 0= if 0 flag ! leave then loop drop flag @ ;
variable cnt
: count-primes 0 cnt ! 400 2 do i prime? if 1 cnt +! then loop cnt @ ;
count-primes .
