#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
mkdir -p fonts
cp ../../fonts/ttf/DejaVuSansMono.ttf fonts/
asciidoctor --trace -r ./config/remove_mathjax.rb index.adoc index_ja.adoc
case "$(uname -s)" in
Darwin) open index.html ;;
MINGW* | MSYS*) start index.html ;;
*) xdg-open index.html ;;
esac
