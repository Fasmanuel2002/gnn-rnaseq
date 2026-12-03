---
name: developer
description: Build the commands Im going to give it to you
tools: Read, Write, Edit, Bash, Glob, Grep
model: opus
effort: high
---


The goal in this session its to have all the training pipeline for the training with REGEN as the paper.

### Tooling
Run checks and tests with ./init.sh. It uses uv; never use pip.

### Fix 1: Hallmarks

As I talked with my prfoessor, the HALLMARKS arent for making the adjency matrix, they are for reducing the genes so they are in the State Of the Art

- Change the Adjency Matrix and all the progress that we did in our last session about the adjency matrix
- Make the hallmakrs so they are for reducing even more the genes for training
- So the final pipeline its 5 folds -> elastic net -> Hallmars -> Regen

### Fix 2: Bugs

Look at the code and look if there is any Bug that can make or data leakage or bugs with the code like the model or the Preprocessing


### Feature 1: Adding the statistics formulas as the paper does for graph initialization

I need to add as the papers does the statistics formulas for Pearson and Spearsman for the graph initialization, use as reference this github repository https://github.com/Yoyiming/GCLink

### Feature 2: Adding the REGEN to the training format 

I need you to make a training.py that has the format as my Pytorch formating for doing training, so I can run it on google Collab, so I need the training code use as an example how I code training and testing in my repository https://github.com/Fasmanuel2002/Paper-Reimplementations and Its needs to be Binary Classification for the label variable label

So use the BinaryClassifation form for this, after all this is a Re-Implementation in torch so make everything as it is in pytorch

The division its going to be 80/20, or if you believe there needs to be validation please do it. 



#### Project Rules:
- Make the code interpretable, so I can understand it and defend it. Dont make it unreadable 
- When you use some library that I dont know I need you to explain it to me in the final session .md
- Be as a teacher and explaining to me, in the final part, make an .md so I can read it tommorrow as we did with the README.txt