# Node-2 artifact export — 20261207T1606Z

- repo: `/home2/home/yash_gupta/btp_ir`
- git HEAD: `548c7049cadfa12382cfd2773a242942a348aab3`
- files: 246
- bytes: 1887778

## Included
Chain logs are gzipped (full) plus a filtered events file and tail.
Metrics JSON/CSV/MD exclude raw predictions; runs/refs are metadata only.

## Excluded deliberately
Model weights (`*.pt`), raw predictions (`results/preds`), datasets, caches.

## squeue at export
```
     JOBID PARTITION         NAME    STATE       TIME   TIME_LIMIT  NODES NODELIST(REASON)
```

## STATUS queue counts (if present)
```
      4 
      1 `7e8c3337fd43d363b38aeadd837ae1ad7f790b98a3865d6914cc7f51dcae09c4`
      1 `a5645f73fc95b67a94268e00bf7680f3541dcdb60ef9ff46ea371bb29f493850`
     75 blocked
     22 done
      1 `ef9fd7365cbfbc3380aedd53b6824b909f45dd3f44361c1c1170dac5ab81fabf`
      1 file
     58 pending
      1 sha256
      1 status
```
