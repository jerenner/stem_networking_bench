Y=~/claude_work/doeels_supervisor.yaml
echo "-- lines 165-200 of the current yaml (password lines hidden):"
sed -n 165,200p $Y | grep -v -i password | cut -c1-170
echo
echo "-- diff: .bak_before_cam90 -> current (password lines hidden):"
diff <(grep -v -i password $Y.bak_before_cam90) <(grep -v -i password $Y) | cut -c1-170
echo
echo "-- diff: .bak-1103 -> current (password lines hidden):"
diff <(grep -v -i password $Y.bak-1103) <(grep -v -i password $Y) | cut -c1-170
