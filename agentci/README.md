# AgentCI
Compares two agent test runs and returns PASS / FAIL / INCONCLUSIVE per scenario.

Input: JSONL, one trial per line: `{"scenario":"name","passed":true}`

Method: Newcombe (Wilson-based) 95% interval on the change in pass rate, judged against an allowed drop.
Limits: no multiple-comparison correction yet; sample data is synthetic.

## Run
    npm test
    npx vercel dev     # local
    npx vercel --prod  # deploy
