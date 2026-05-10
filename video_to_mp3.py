# Converting videos to mp3 (pipeline)
import os 
import subprocess

files = os.listdir("videos") 
for file in files: 
    name = file.replace(".mp4", "")

    input_path = os.path.join("Videos", file)
    output_path = os.path.join("audios", name + ".mp3")
    
    subprocess.run([
            "ffmpeg", "-i", input_path,
            output_path
        ])