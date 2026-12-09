# Final presentation – script to read while recording
Read the text under each slide while that slide is on screen and point with the mouse at what the text names. Timings assume about 140 words per minute.

**Total speaking time: about 9:19.** Leave a short pause on each slide for pointing; stay under 10:00.

## Slide 1 – Do vision models see the defect, or a shortcut?  (~0:39)

Hello, we are team Classified documents. Our question for the whole project is simple: when a vision model classifies a steel defect, does it really look at the defect, or does it rely on a shortcut? We studied this in two phases. In Phase I we only looked at the models from the outside, by changing the input images. In Phase II we looked inside ResNet-18. Pair A, Tina and Mehdi, used AI in Phase I and worked without AI in Phase II. Pair B, Neda and Reza, did the opposite.

## Slide 2 – A model can be 100% correct for the wrong reason  (~0:39)

Our task is to classify six types of surface defects on hot-rolled steel, using the NEU dataset: one thousand eight hundred grayscale images with bounding boxes around the defects. We split it once, so both pairs work on the same two hundred seventy test images. We compare a fine-tuned ResNet-18 and zero-shot CLIP. ResNet-18 is one hundred percent correct on clean test images. But in a factory, light, camera and orientation change. If the model learned a shortcut, it fails without warning. So we ask where it fails, and why.

## Slide 3 – We changed the input and watched the predictions  (~0:43)

Phase I is a black-box analysis, and both pairs started from the same data. We took the two hundred seventy test images and created twenty-four versions of each: the clean image, plus changes in brightness, contrast, blur, noise and rotation. Both models predicted every version, which gives one shared table of about forty thousand predictions. Two numbers already tell the story. ResNet-18 goes from one hundred percent on clean images to twenty-two percent under strong noise, which is close to chance. And CLIP is near chance even on clean images. From here, each pair analysed the table in its own way.

## Slide 4 – Each perturbation has its own “sink” class  (~0:43)

Pair A worked with AI in Phase I. Together with Claude they built an interactive explorer with six linked views, and you can click down to the single images. This is the first view: accuracy for every class under every condition. Dark is correct, light is wrong. The errors are not random. Each perturbation pulls the predictions toward its own sink class: under noise the model answers patches, under strong blur and low contrast it answers inclusion. And look at rolled-in scale under rotation: zero at ninety and two hundred seventy degrees, but one hundred percent at one hundred eighty.

## Slide 5 – The failures are class-specific  (~0:48)

Pair B did Phase I without AI, with pandas and seaborn in a notebook: five static figures, each answering one question. This heatmap shows ResNet-18 accuracy per class and condition, forty-five images per cell. The failures are class-specific: at the mildest blur, crazing and rolled-in scale drop to zero, while inclusion stays at one hundred percent. Pair B also checked whether confidence can be trusted. For ResNet mostly yes, the median confidence is 0.996 when it is right and 0.41 when it is wrong. For CLIP there is no signal at all. And CLIP depends on the prompt wording: the same images, with different prompts, flip inclusion from ninety-one percent to zero.

## Slide 6 – A 90° turn breaks rolled-in scale because of its texture direction  (~0:47)

The deepest Phase I result came from asking why rotation breaks rolled-in scale. Pair A measured the texture direction of every training image. Each dot is one image. All rolled-in scale images run left to right, so the model never saw this class turned by ninety degrees, and after the turn it gets zero percent. Scratches appear in both directions and survive. But inclusion is also one-directional and still keeps eighty-four percent, so direction is not the whole story. This left one open question for Phase II: when the model fails, does it look at the wrong place, or does it look at the right place and read it wrongly?

## Slide 7 – Does the model look inside the defect box?  (~0:45)

Phase two. Pair A worked without AI and used Grad-CAM, which shows which part of the image drove the decision. We compare it with the defect boxes. The first metric, the share of heat inside the box, turned out to compare box sizes: pitted-surface boxes cover eighty-one percent of the image, scratches eighteen. This was found when the pipeline was later reviewed with AI. So we divide by box area: one means chance. Under strong noise, wrong predictions score 1.04, so attention is spread at chance level. And note the very low cells for rolled-in scale after a ninety-degree turn, and for crazing under blur.

## Slide 8 – After a 90° turn it looks at the right place, and reads it wrong  (~0:33)

Here are four test images under four conditions, with the defect boxes in green. For rolled-in scale turned ninety degrees, the model still looks at the defect: enrichment for its prediction is 1.53. But the evidence for the true class drops to 0.21. So the model looks at the right place, but reads the turned texture as another class. Blur shows the same pattern for crazing and rolled-in scale. Under noise, the heat no longer follows the boxes.

## Slide 9 – Two different ways to fail  (~0:29)

The second technique projects the model's last-layer features with t-SNE. On clean images the six classes form six clusters. After a ninety-degree turn, rolled-in scale moves next to crazing. Under strong noise, all classes merge into one mass. So there are two ways to fail: noise destroys both where the model looks and what it represents; rotation keeps where it looks, but maps it to the wrong class.

## Slide 10 – Errors move the whole representation  (~0:53)

Pair B worked with AI in Phase two and used a different technique: for every test image, we looked up its ten nearest training images inside the model. For eighty-six percent of the wrong predictions, those neighbours belong to the wrongly predicted class. So the whole representation moves, as you see on the left for rolled-in scale turned ninety degrees. Small tilts of fifteen or thirty degrees barely matter. The AI also suggested a new test: in Phase one we added colour noise to gray images. With gray noise, accuracy more than doubles. So part of our noise failure came from how we added the noise. One caution: our model was retrained, and under noise its sink class differs from Pair A's retrained model.

## Slide 11 – What changed when we worked with AI  (~0:51)

Now the AI-for-vis reflection. With AI, both pairs got a first version much faster, but the time moved into checking. In Phase one, one AI explanation failed on a counter-example. Without AI, Pair B was slower, but every number came straight from the table. In Phase two, Pair A's first version without AI had two problems nobody noticed: most test images were training images, and the metric measured box size. An AI review found both, but also gave two wrong numbers of its own. With AI, Pair B got a full notebook and explorer in one step and a new test idea, but the code did not run as written, so we checked every number against the data.

## Slide 12 – The AI was most useful when we made it check numbers  (~0:43)

Across both phases we saw the same failure patterns. In Phase I: code that was never run, a silent design flaw where noise was added in color to grayscale images, and a chart axis that hid the key data. In Phase II the AI gave a count for the whole dataset as if it were the test set, took a mean from just two images, and assumed our team roles instead of asking. What worked best was simple: give the AI the raw CSVs and ask it where each number comes from. All our records are in the ai-interactions folder.

## Slide 13 – 100% on clean images hides three different weaknesses  (~0:46)

To conclude. ResNet-18 is one hundred percent correct on clean images, but this hides three different weaknesses. Under noise, the model no longer looks at the defect and its representations collapse. Under rotation, it looks at the right place but reads the turned texture as another class, because rolled-in scale only ever ran left to right in training. Under blur, the fine texture disappears and crazing and rolled-in scale become inclusion. For a real factory this means: train with rotations, and test with noise and blur before deployment. And for our process: the AI made us faster, but only checking against the data made us right. Thank you.
