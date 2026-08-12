## What this is for
Some cameras extend their dynamic range by taking two pictures consecutively, one in a higher range and one in a lower range. The lower range image will cut out at the brighter spots of the picture, whereas the higher range image will lose the darker parts. Usually cameras do this automatically, but sometimes one may need to combine these lower and higher range pictures manually.
## Brief explanation of each file
**fuse_thermal.py** takes two CSV files representing pixel values (with values being temperature in degrees C because I am using a thermal camera): one low range and one high range, detects the clipped area of the low range image, and replaces the clipped pixels with ones from the high range image. fuse_thermal must be put in the same directory as batch_videos or frames_to_video for them to work, as they both depend on it.

**frames_to_video.py** takes a folder full of CSV files that make up frames of a video, with uncombined low and high range files, and first stitches the low and high range frames together using fuse_thermal.py, then combines them into an mp4. The csv files must be named in this fashion: low_<N>.csv or high_<N>.csv, e.g. low_568.csv high_569.csv high_570.csv low_571.csv, where <N> is a single global frame counter (that does not have to start from zero).

**batch_videos.py** just creates multiple videos in parallel if you need to process a lot of videos at once.
