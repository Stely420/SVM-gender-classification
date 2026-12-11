import numpy
import tkinter
import librosa
import subprocess
import sounddevice
from tkinter import filedialog
from sklearn.svm import SVC
subprocess.run("cls",shell=True)
GREEN   = "\033[32m"
GOLD = "\033[38;2;255;215;0m" 
MAG = "\033[35m"
SKY_BLUE = "\033[94m"
WHITE = "\033[37m"
RESET = "\033[0m"

x_train = [
    # MALE:
     [-15, 15, 100],
     [-16, 45, 161],
     [-15, 12, 110],
     [-16, 20, 120],
     [-14, 18, 130],
     [-15, 19, 140],
     [-17, 21, 150],
     [-17, 38, 145],
     [-17, 31, 102],
     [-18, 60, 107],
     [-15, 17, 100],
     [-14, 22, 100],
     [-16, 20, 90],
     [-10, 16, 1],
     [-18, 50, 50],
   # FEMALE:
   [-5,  80, 160],
   [-6,  47, 190],
   [-4,  36, 180],
   [-5,  40, 170],
   [-7,  35, 200],
   [-8,  58, 400],
   [-8,  50, 180],
   [-5,  75, 175],
   [-6,  39, 169],
   [-4,  36, 200],
   [-5,  60, 179],
   [-7,  35, 180],
   [-8,  60, 175],
   [-8,  55, 180],
]
#    python "d:/Четвърти курс/AI Project/app_testing/app6.py"
y_train = ["Male","Male","Male","Male","Male","Male","Male","Male" ,"Male", "Male", "Male", "Male", "Male", "Male", "Male",
           "Female", "Female", "Female", "Female", "Female", "Female", "Female", "Female", "Female", "Female", "Female", "Female", "Female", "Female"]

SVM = SVC(kernel='linear')#rbf,poly probability=True
SVM.fit(x_train, y_train)

def extract_features(file, sample_rate):
   
    mfcc = numpy.mean(librosa.feature.mfcc(y=file, sr=sample_rate))

    fmin, fmax = 50, 400
    pitches = librosa.yin(file, fmin=fmin, fmax=fmax)

    hz = numpy.median(pitches)

    valid_pitches = pitches[pitches < (fmax - 10)]
    
    if len(valid_pitches) > 0:
        pitch_variance = numpy.std(valid_pitches)
    else:
        pitch_variance = 0.0


    print(f"\n{GOLD}MFCC: {mfcc:.2f}\n{GREEN}Отклонение от базовата честота: {pitch_variance:.2f} Hz{RESET}\nЧестота на гласа: {hz:.2f} Hz\n")
    return mfcc, pitch_variance, hz

def evaluate(audio,sample_rate):
     
     mfcc, variance, hz = extract_features(audio, sample_rate)
    
     prediction = SVM.predict([[mfcc, variance, hz]])[0] # SVM.predict_proba*100

     if prediction == "Male":
        color = "blue"
        prediction="мъжки глас"
     else:
        color = "magenta"
        prediction="женски глас"

     result_label.config(text=f"Мисля, че това е {prediction}", fg=color)

def audiofile():
    
    file = filedialog.askopenfilename(filetypes=[("Audio Files", "*.wav *.mp3 *.m4a")])
    if not file:
        return 
        
    result_label.config(text="Анализирам файла...", fg="gold")
    window.update() 
    print(f"Текущ обработван файл:  {file}")

    audio, sample_rate = librosa.load(file)
 
    evaluate(audio,sample_rate)

def livetest():

    sample_rate = 22050 #default: 44100
    duration = 3
    result_label.config(text=f" Recording for {duration} seconds... Speak!", fg="red")
    window.update() 

    recording = sounddevice.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
    sounddevice.wait() 
    
    result_label.config(text="Analyzing live audio...", fg="black")
    window.update()
    
    audio = recording.flatten()
  
    evaluate(audio,sample_rate)


window = tkinter.Tk()
window.title("Класификатор")
window.geometry("400x350")

choose_label = tkinter.Label(window, text="Избери опция", font=("Bahnschrift", 16, "bold"))
choose_label.pack(pady=20)

choose_file_btn = tkinter.Button(window, text="Файл", command=audiofile, font=("Bahnschrift", 12, "bold"), width=20)
choose_file_btn.pack(pady=10)

live_test_btn = tkinter.Button(window, text="Тест на живо", command=livetest, font=("Bahnschrift", 12, "bold"), width=20)
live_test_btn.pack(pady=10)

result_label = tkinter.Label(window, font=("Bahnschrift", 14))
result_label.pack(pady=20)
#    python "d:/Четвърти курс/AI Project/app_testing/app6.py"
window.mainloop()
