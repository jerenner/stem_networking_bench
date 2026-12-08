# READ-ONLY: 20 pings from each local 100GE port source IP to each board data IP; prints loss per path.
echo "host: $(hostname)  $(date)"
for d in enP5p3s0f0np0 enP5p3s0f1np1; do
  s=$(ip -4 -o addr show $d 2>/dev/null | grep -o '192\.168\.3\.[0-9]*' | head -1)
  [ -z "$s" ] && { echo "$d: no 192.168.3.x address"; continue; }
  for t in 16 17 18 19 20 21 22 23; do
    ( r=$(ping -c 20 -i 0.2 -W 1 -I $s 192.168.3.$t 2>&1 | grep -E "packet loss"); echo "$d src $s -> 192.168.3.$t : $r" ) &
  done
  wait
done | sort
