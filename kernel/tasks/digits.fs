: digsum 0 swap begin dup while 10 u/mod swap rot + swap repeat drop ;
: pow 1 swap 0 do over * loop nip ;
2 14 pow digsum 3 9 pow digsum + .
