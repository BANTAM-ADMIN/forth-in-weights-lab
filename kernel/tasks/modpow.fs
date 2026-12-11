: mulmod >r um* r> um/mod drop ;
: modpow 1 swap 0 do over 1009 mulmod loop nip ;
7 123 modpow .
