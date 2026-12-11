: bits 0 swap begin dup while dup 1 and rot + swap 1 rshift repeat drop ;
variable cnt
: count3 0 cnt ! 501 1 do i bits 3 = if 1 cnt +! then loop cnt @ ;
count3 .
