# Forecast\_Project


In this project I intend to analyze the Employment-to-Population Ratio in the US for the last 20 years. Because there are several sources to create the broader data set tha then was reduced, I will only list the only dataset that was actuallly used and store the rest of the .csv in the Data Folder. ([https://www.bls.gov/charts/employment-situation/employment-population-ratio.htm](https://www.bls.gov/charts/employment-situation/employment-population-ratio.htm)) The general structure of this repository is:

- Data: All the .csv used to build the main dataset

- References: All the literature used for this project. 

- Graphics: The plots that are present in the project. 

- Employment-to-PopulationRatio\_DanteFranco.pdf: The final version of the entire project in pdf with the description of the choices and all the steps used. 

- MainDataSet.csv: The document that holds all the data which was used in this project.

- Tests.py : The additional tests that weren’t in-built within Python

- Regression.py: All the output generated, plots and other information fro this project was obtained from this script. 

- DataProcessing.py: Document that explains how I built the dataset. 

For this project I used Positron with Python version 3.13.15. The process to replicate this project is as following:

1. Open DataProcessing.py and run all the code. The code is meant to place the Main data set used outside of the Data folder. 

2. Open Regression.py and Tests.py and run only Regression.py. After the initial imports, the script imports Main and trim everything except the Employment-to-Population Ratio. There is no further actions needed. 

I made this to only run the entirety of each code but, if you want to, you can run cell by cell. I decided to manually transcribe the data to the pdf so the presentation may not be the same comparing both the scripts and the pdf but it followed the same structure. I tried to comment everything but at the beginning of each individual cell I added a very short description of what step its being made. 

