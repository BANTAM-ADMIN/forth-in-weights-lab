: tri dup 1+ * 1 rshift ;
: largest 1 begin dup 1+ tri 20000 u< while 1+ repeat tri ;
largest .
