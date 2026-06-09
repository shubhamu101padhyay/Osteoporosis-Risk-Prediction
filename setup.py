from setuptools import setup, find_packages

setup(
    name="Osteoporosis Risk Prediction",
    version="1.0.0",
    Author="Shubham Upadhyay",
    Author_email= "shubham101upadhya@gmail.com",
    packages=find_packages(),
    install_requires=['pandas','numpy','matplotlib','seaborn','scikit-learn']

)