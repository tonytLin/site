for file in *.jpg; do
  [ -e "$file" ] || continue
  ffmpeg -i "$file" -q:v 80 -vf="scale=432:-1" -pix_fmt yuv420p "${file%.*}.webp"
done
