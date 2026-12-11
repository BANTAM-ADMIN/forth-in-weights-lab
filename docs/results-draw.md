# Results: a picture drawn on the machine in the weights

2026-11-17. Code: `fiw/draw35.py` (the run and the terminal view), `fiw/draw_page.py`
(the page). To watch: `./draw.sh`. The replay: `docs/forth-mandelbrot.html`. No design
note; the user asked to see it.

A Mandelbrot set, 64 by 32 points, worked out by eight Forth words typed at
hexaforth's kernel and compiled by it inside the stock Qwen3.5 model of `forth35.py`.
The arithmetic is 16-bit fixed point, 64 to the unit, up to 16 steps a point. The
machine has no display: each point's count goes out through the character port, one
value a point, row by row, and those values are the picture.

| | |
|---|---|
| Kernel compiling the eight words, in the model | 1,718,778 tokens, every one the model's own |
| Drawing the frame | 1,366,851 instructions, 9,131,805 tokens, every one the model's own |
| The model's time | 1,189 s: 7,680 tokens a second, 1,150 instructions a second, 6.7 tokens an instruction |
| The picture | the same 2,048 values the reference machine gives |

As everywhere here, the reference machine ran ahead and the model was checked to say
each token of the trace itself, 4,096 at a time. Another copy of the same run shared
the card while this one was timed, so alone it would be faster.

The page keeps, for each point, six instructions from about a hundred into its sum
and the one that sends its count out. The whole trace would be 9.1 million tokens.
