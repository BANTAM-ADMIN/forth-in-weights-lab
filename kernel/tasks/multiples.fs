variable acc
: mult? dup 3 u/mod drop 0= swap 7 u/mod drop 0= or ;
: sum-mult 0 acc ! 300 1 do i mult? if i acc +! then loop acc @ ;
sum-mult .
