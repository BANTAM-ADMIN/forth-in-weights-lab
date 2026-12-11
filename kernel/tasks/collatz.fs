: step dup 1 and if 3 * 1+ else 2/ then ;
: collatz 0 swap begin dup 1 <> while step swap 1+ swap repeat drop ;
97 collatz .
