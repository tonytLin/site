# for file in *.jpg; do
#   [ -e "$file" ] || continue
#   ffmpeg -i "$file" -q:v 80 -vf="scale=432:-1" -pix_fmt yuv420p "${file%.*}.webp"
# done
# $file=$1
ffmpeg -i "$1" -q:v 80 -vf "scale=432:-1" -pix_fmt yuv420p "${1%.*}.webp"
