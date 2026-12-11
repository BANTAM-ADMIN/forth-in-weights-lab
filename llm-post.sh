#!/bin/sh
# Posts every request in out/llm/ that has no answer yet to the model server
# and saves the answer beside it.  This is the only step that runs outside
# the container: it is curl and nothing else.
URL="${LLM_URL:-http://127.0.0.1:8085/v1/chat/completions}"
cd "$(dirname "$0")/out/${LLM_DIR:-llm}" || exit 1
for req in *.req.json; do
    resp="${req%.req.json}.resp.json"
    [ -s "$resp" ] && continue
    start=$(date +%s)
    curl -s -m 900 -H 'Content-Type: application/json' --data-binary "@$req" "$URL" -o "$resp"
    echo "$req: $(wc -c < "$resp") bytes, $(( $(date +%s) - start )) s"
done
