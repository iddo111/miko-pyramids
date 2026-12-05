#!/bin/bash
# Crawl the topics again and again until the run's time budget is spent (GitHub jobs end at 6 h).
END=$(( $(date +%s) + ${BUDGET_MIN:-320} * 60 ))
while [ $(( $(date +%s) + ${MINUTES:-25} * 60 + 300 )) -lt $END ]; do
  echo "$(date -Is) ROUND" >> findings/progress.log
  while IFS= read -r Q; do
    [ -z "$Q" ] && continue
    [ $(( $(date +%s) + ${MINUTES:-25} * 60 + 300 )) -ge $END ] && break 2
    echo "$Q" > /tmp/one.txt; bash run.sh /tmp/one.txt
    git add state findings && git commit -qm "miko: $Q" && { git pull -q --rebase --autostash -X theirs; git push -q; } || true
  done < topics.txt
done
