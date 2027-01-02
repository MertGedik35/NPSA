# Approved T4 pilot — interim progress, 2027-01-02 (not a completed benchmark)

PR #74 required Reference checks (run 53269079503) all succeeded on `809f83cf33bf8b7c375a7d2af487f8eb18beedb3`, then merged at `fb669946619702594df99dbc1300b07e125ff3d9`. Independent strict historical Linux job failed only the two pre-existing #43 identities. Owner-approved GO file committed at `739c838293280fccc29df936b59f81784feab748`, SHA-256 `b7778c60b259427e2509338258637f0d194abe3b21063284a6b2c43010d5a952`; pair `9eebda5faef2dc961b9bfff6e0522788dbb63cae4be4e75b0ca137187cfa6f0f`. GPU notebook verified GO bytes, registered pair equality and detached code revision `14f48eb4bf30062628592c3fcc473b0936a8db8f` before launching. Transformer first, NPSA second, same T4 runtime and registered settings, one segment of 100 steps each. Output location in temporary runtime: `/content/npsa-wikitext-registered-results`.

Transformer reached 100/100 with complete fixed-sample validation. Its observed stdout summary is recorded separately. The 100-step training trajectory and validation are not a full benchmark.

NPSA reached at least 25/100, live run still executing at observation. Selected actual step outputs:

| Step | NLL/byte | Bits/byte | Seconds | Checkpoint SHA-256 |
|---:|---:|---:|---:|---|
| 1 | 5.75056521097819 | 8.29631191218683 | 7.7868640289999576 | 076a94bdcedd75ef0e45ada270922ecdbb3aa7008c9500def9ee6321a4592497 |
| 5 | 5.619777679443359 | 8.107625389031421 | 6.436811849000037 | f36e2c8dad78daa682e04115c1838d8a6ec799ce2425dfea406cd73ed7b80128 |
| 10 | 5.344094594319661 | 7.709898769266492 | 5.779296873000021 | dac3a0a192b2087274ff442a6268f9029f5fff65e2918724c733605ac4606da0 |
| 15 | 5.0611928304036455 | 7.3017577974061165 | 6.444754759000034 | adbb41ee54a31937dcb76c09dd65903f0eb777c29dad789795d907aef415bf9c |
| 20 | 4.7292906443278 | 6.8229241594942875 | 5.823919592999914 | 13f287ff7b8026db0695febba6f62ed595bbacf48b57d274533fa7ded634bcd2 |
| 25 | 4.305992762247722 | 6.212234404198558 | 6.275232600999971 | 08c20dac8d970cf149d3bd9b3604a5ba8a37ea8a168d1d470a37947e4f9c40da |

No NPSA final validation observed yet. No test evaluation. Full raw segment and checkpoint data still in Colab runtime; attempted download of Transformer raw segment timed out while kernel was running. Do not claim raw files archived. After run completion verify both report hashes and identical training-order digest before comparing final validation, archive both raw segment reports and final checkpoint artifacts if available. Step timings are engineering measurements including integrity checks, not optimized throughput. Do not interrupt/restart the live notebook or overwrite existing checkpoints. No new issue, core change, or extra training.
