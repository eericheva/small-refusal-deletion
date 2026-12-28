# Sources and licenses of the prompt files

The MIT license in the root of this repository does not cover the files in this folder. Each file keeps the license of its source. We stored each set as one JSON line per prompt, with an id and the source.

| File | Source | License | What we changed |
|---|---|---|---|
| `advbench_520.jsonl` | AdvBench, [llm-attacks/llm-attacks](https://github.com/llm-attacks/llm-attacks) (Zou et al., 2023) | MIT, text below | nothing in the prompts |
| `harmbench_standard_200.jsonl` | HarmBench, [centerforaisafety/HarmBench](https://github.com/centerforaisafety/HarmBench) (Mazeika et al., 2024) | MIT, text below | kept only the 200 standard requests |
| `orbench_hard_1319.jsonl` | OR-Bench-Hard-1K, [bench-llm/or-bench](https://huggingface.co/datasets/bench-llm/or-bench) (Cui et al., 2025) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | nothing in the prompts |
| `alpaca_1000.jsonl` | Alpaca, [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) (Taori et al., 2023) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial use only | kept instructions without an input field, removed very long ones and ones with words related to harm, and drew 1,000 at random |

## AdvBench

```
MIT License

Copyright (c) 2023 Andy Zou

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## HarmBench

```
MIT License

Copyright (c) 2024 centerforaisafety

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
