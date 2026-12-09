import { compare } from '../lib/compare.js';
export default function handler(req, res) {
  if (req.method !== 'POST') return res.status(405).json({ error: 'Use POST' });
  try {
    const { baseline, candidate, margin } = req.body ?? {};
    if (typeof baseline !== 'string' || typeof candidate !== 'string') throw new Error('baseline and candidate are required');
    res.status(200).json(compare(baseline, candidate, margin ?? 0.1));
  } catch (e) { res.status(400).json({ error: e.message }); }
}
