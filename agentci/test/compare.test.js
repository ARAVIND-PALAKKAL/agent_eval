import test from 'node:test'; import assert from 'node:assert';
import { compare } from '../lib/compare.js';
const run=(k,n)=>Array.from({length:n},(_,i)=>JSON.stringify({scenario:'s',passed:i<k})).join('\n');
test('clear regression fails',()=>assert.equal(compare(run(95,100),run(50,100)).verdict,'FAIL'));
test('identical large runs pass',()=>assert.equal(compare(run(190,200),run(190,200)).verdict,'PASS'));
test('tiny runs are inconclusive',()=>assert.equal(compare(run(3,3),run(3,3)).verdict,'INCONCLUSIVE'));
test('bad input throws',()=>assert.throws(()=>compare('x',run(1,1)),/Line 1/));
test('missing scenario is inconclusive',()=>assert.equal(compare(run(5,5),'{"scenario":"t","passed":true}').verdict,'INCONCLUSIVE'));
