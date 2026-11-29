---
layout: post
title: "Functions"
date: 2026-11-29
description: "Functions are the patterns ML and Deep Learning try to learn from data: linear, quadratic, cubic, and higher powers."
excerpt: "Functions are really really important in Machine Learning and Deep Learning: the patterns we learn from data."
---

Functions are really really important in Machine Learning and Deep Learning. All the problems you are going to work with in Machine Learning (Supervised Learning: classification, regression, or Unsupervised Learning: clustering) we are trying to find the function that best approximates the problem and gives us the best result on test data. In other words: we are trying to predict the function that best fits the given dataset and can predict values for unseen data.

You have heard of this term **"learning patterns from data"**. Those patterns are these functions. The data has some hidden relationship inside it, and Machine Learning / Deep Learning is basically about finding that function (that pattern) from the data.

It may not make sense at the moment if you are new to this field, but as I move next and present you the functions, you will understand better how useful they are in ML, and how all of Deep Learning / ML basically lies in predicting or approximating those functions using different algorithms that we call these days "Machine Learning" or "Deep Learning".

So we are not gonna waste a lot of time, let's get started with functions.

This post is going to start with these functions:

1. **Linear Function**
2. **Quadratic Function**
3. **Cubic Function**
4. **Higher powers** ($x^4$, $x^5$, ...)

## 1. Linear Functions

The simplest form is the identity:

{% raw %}
$$
f(x) = x
$$
{% endraw %}

or more generally:

{% raw %}
$$
f(x) = ax + b
$$
{% endraw %}

- $x$ is an independent variable
- $y = f(x)$ is a dependent variable
- $a$ is the **slope** (whether the line increases, decreases, or stays constant)
- $b$ is the **y-intercept** (the value of $y$ when $x = 0$)

### Example: student grade vs hours studied

Let's take a simple but real-feeling example. Suppose we have this linear function:

{% raw %}
$$
f(x) = 0.5x + 2
$$
{% endraw %}

Here $x$ = hours studied (per day), and $f(x)$ = student grade on a scale of **1 to 4** (4 is highest).

So what does this mean in plain words?

- if a student studies **0 hours**, the grade is $0.5(0) + 2 = 2.0$
- if a student studies **2 hours**, the grade is $0.5(2) + 2 = 3.0$
- if a student studies **4 hours**, the grade is $0.5(4) + 2 = 4.0$

So every extra hour of study raises the grade by **0.5** (that is our slope $a$), and even with zero study the starting grade is **2** (that is our intercept $b$). Of course in real life grades are never this clean, but this is the kind of pattern / relationship we are talking about.

When working with Machine Learning algorithms, this function will be *unknown*. You only have student numbers in a dataset (hours studied, grades), and different ML algos will try to **learn this pattern from data**. That learned pattern is the function itself.

I also show the **derivative** of it below. At the moment just look into it, it plays a vital role in **gradient descent** (it's just a weights-updation algorithm). In coming blogs and notebooks I will explain backpropagation, and there I'll cover this in detail.

For a linear function $f(x) = ax + b$, the derivative is simply the constant slope:

{% raw %}
$$
f'(x) = a
$$
{% endraw %}

So for $f(x) = 0.5x + 2$, the derivative is **0.5**. Why?

- $2$ is a constant, so its derivative is **0**
- derivative of $x$ is **1**, so derivative of $0.5x$ is $0.5 \times 1 = 0.5$

And that **0.5** means: each extra hour of study raises the grade by **0.5**.

![Student grade vs hours studied, linear function and its derivative]({{ '/assets/images/functions/linear_function.png' | relative_url }})

```python
# bring in numpy so we can make number arrays easily
import numpy as np
# bring in matplotlib so we can draw the graph
import matplotlib.pyplot as plt


# this is our linear function: f(x) = a*x + b
def linear(x, a=1, b=0):
    # multiply x by slope a, then add intercept b
    return a * x + b


# derivative of a linear function is just the constant slope a
def derivative(x, a=1):
    # make an array the same size as x, filled with the slope a
    return np.ones_like(x) * a


# student grade example: grade = 0.5 * hoursStudied + 2
a = 0.5   # slope (each extra hour raises grade by 0.5)
b = 2     # intercept (grade when student studies 0 hours)

# make 200 evenly spaced hour values from 0 to 5
x = np.linspace(0, 5, 200)

# open a figure window with a comfortable size
plt.figure(figsize=(8, 5))

# draw the linear function 0.5x + 2 as a blue line
plt.plot(x, linear(x, a=a, b=b), label='0.5x + 2', color='blue', linewidth=2)
# draw the derivative (constant slope 0.5) as a red dashed line
plt.plot(x, derivative(x, a=a), label='Derivative = 0.5', color='red', linestyle='--')

# mark three student points: 0 hrs -> 2.0, 2 hrs -> 3.0, 4 hrs -> 4.0
plt.scatter([0, 2, 4], [linear(0, a, b), linear(2, a, b), linear(4, a, b)], color='blue', zorder=5)

# axhline draws a HORIZONTAL line; 0 here means y=0, so this line is the x-axis
plt.axhline(0, color='black', linewidth=0.5)
# axvline draws a VERTICAL line; 0 here means x=0, so this line is the y-axis
plt.axvline(0, color='black', linewidth=0.5)

# add a light grid so the graph is easier to read
plt.grid(True, linestyle='--', alpha=0.7)
# show the legend with our labels
plt.legend()
# give the plot a clear title
plt.title('Student Grade vs Hours Studied (Linear Function) and its derivative')
# label the x-axis
plt.xlabel('Hours Studied (x)')
# label the y-axis
plt.ylabel('Grade (y)')
# tighten spacing so nothing gets cut off
plt.tight_layout()
# save the figure into images/ so we can use it later in the blog
plt.savefig('images/linear_function.png', dpi=150, bbox_inches='tight')
# finally show the plot
plt.show()
```

## 2. Quadratic Functions

A linear function was a straight line. A **quadratic** function is different: it bends. Its graph is a curve we call a **parabola** (like a U shape, or an upside-down U).

The general form is:

{% raw %}
$$
f(x) = ax^2 + bx + c
$$
{% endraw %}

- $a$ controls how wide / steep the curve is, and whether it opens **up** ($a > 0$) or **down** ($a < 0$)
- $b$ shifts the curve left / right a bit
- $c$ is the **y-intercept** (value when $x = 0$), same idea as before

The simplest quadratic is just:

{% raw %}
$$
f(x) = x^2
$$
{% endraw %}

### Example: ball thrown up in the air

Let's take a simple real example. Suppose you throw a ball straight up, and its height (in meters) after $t$ seconds is:

{% raw %}
$$
h(t) = -t^2 + 4t
$$
{% endraw %}

So here $x$ is time $t$, $a = -1$, $b = 4$, and $c = 0$.

What does this mean in plain words?

- at **0 seconds**, height is $-0 + 0 = 0$ (just leaving your hand)
- at **2 seconds**, height is $-(2)^2 + 4(2) = -4 + 8 = 4$ meters (highest point)
- at **4 seconds**, height is $-(4)^2 + 4(4) = -16 + 16 = 0$ (back on the ground)

So the ball goes up, then comes down. That up-then-down shape is exactly what a quadratic with $a < 0$ looks like. In real life, air and other stuff make it messier, but this is the kind of **pattern** hiding in the data.

Again: when we do Machine Learning, this function may be *unknown*. We only see points (time, height), and the algo tries to **learn this pattern from data**.

### Derivative (short and simple)

For $f(x) = ax^2 + bx + c$, the derivative is:

{% raw %}
$$
f'(x) = 2ax + b
$$
{% endraw %}

Why? Same idea as before:

- $c$ is constant → derivative **0**
- derivative of $bx$ is just **$b$**
- derivative of $x^2$ is **$2x$**, so derivative of $ax^2$ is **$2ax$**

For our ball: $h(t) = -t^2 + 4t$, so

{% raw %}
$$
h'(t) = -2t + 4
$$
{% endraw %}

That derivative is **not constant** anymore (unlike the linear case). It changes with time:

- at $t = 0$: $h'(0) = 4$ → ball is going up fast
- at $t = 2$: $h'(2) = 0$ → ball stops going up (top of the path)
- at $t = 4$: $h'(4) = -4$ → ball is falling down fast

So here derivative means: **how fast the height is changing at that moment** (the speed, roughly). Positive = going up, zero = at the top, negative = coming down.

This is a big deal later in ML / gradient descent: for curved functions, the "slope" is different at every point, so the update step depends on where you currently are.

![Ball thrown up, quadratic function and its derivative]({{ '/assets/images/functions/quadratic_function.png' | relative_url }})

```python
# bring in numpy so we can make number arrays easily
import numpy as np
# bring in matplotlib so we can draw the graph
import matplotlib.pyplot as plt


# this is our quadratic function: f(x) = a*x^2 + b*x + c
def quadratic(x, a=-1, b=4, c=0):
    # square x, multiply by a, add b*x, then add c
    return a * x**2 + b * x + c


# derivative of ax^2 + bx + c is 2*a*x + b (not a constant anymore!)
def derivative_quadratic(x, a=-1, b=4):
    # slope at each point: 2*a*x + b
    return 2 * a * x + b


# ball example: height = -t^2 + 4t
a = -1   # negative so the curve opens downward (goes up then down)
b = 4    # pushes the peak away from t=0
c = 0    # height starts at 0 when t=0

# make 200 evenly spaced time values from 0 to 4 seconds
t = np.linspace(0, 4, 200)

# open a figure window with a comfortable size
plt.figure(figsize=(8, 5))

# draw the quadratic height curve as a blue line
plt.plot(t, quadratic(t, a=a, b=b, c=c), label='h(t) = -t^2 + 4t', color='blue', linewidth=2)
# draw the derivative (changing slope) as a red dashed line
plt.plot(t, derivative_quadratic(t, a=a, b=b), label="h'(t) = -2t + 4", color='red', linestyle='--')

# mark three real points: start (0,0), peak (2,4), land (4,0)
plt.scatter([0, 2, 4], [quadratic(0, a, b, c), quadratic(2, a, b, c), quadratic(4, a, b, c)], color='blue', zorder=5)

# axhline draws a HORIZONTAL line; 0 here means y=0, so this line is the x-axis
plt.axhline(0, color='black', linewidth=0.5)
# axvline draws a VERTICAL line; 0 here means x=0, so this line is the y-axis
plt.axvline(0, color='black', linewidth=0.5)

# add a light grid so the graph is easier to read
plt.grid(True, linestyle='--', alpha=0.7)
# show the legend with our labels
plt.legend()
# give the plot a clear title
plt.title('Ball Thrown Up (Quadratic Function) and its derivative')
# label the x-axis
plt.xlabel('Time t (seconds)')
# label the y-axis
plt.ylabel('Height h(t) (meters)')
# tighten spacing so nothing gets cut off
plt.tight_layout()
# save the figure into images/ so we can use it later in the blog
plt.savefig('images/quadratic_function.png', dpi=150, bbox_inches='tight')
# finally show the plot
plt.show()
```

## 3. Cubic Functions

A linear was a straight line. A quadratic bent once (a U / upside-down U). A **cubic** function can bend again: the curve can go down, then up (or up, then down), like an S-ish shape.

The general form is:

{% raw %}
$$
f(x) = ax^3 + bx^2 + cx + d
$$
{% endraw %}

- $a$ is the main cubic term (if $a \neq 0$, it is really cubic)
- $b$, $c$ shape / tilt the curve a bit
- $d$ is the **y-intercept** (value when $x = 0$)

The simplest cubic is just:

{% raw %}
$$
f(x) = x^3
$$
{% endraw %}

### Example: volume of a cube box

A real cubic you already know: the **volume** of a cube. If each side of a box is $x$ meters long:

{% raw %}
$$
V(x) = x^3
$$
{% endraw %}

So here $a = 1$, and $b = c = d = 0$.

What does this mean in plain words?

- if side is **1 m**, volume is $1^3 = 1$ cubic meter
- if side is **2 m**, volume is $2^3 = 8$ cubic meters
- if side is **3 m**, volume is $3^3 = 27$ cubic meters

Notice how volume jumps much faster as the side gets bigger (1 → 8 → 27). That "grows faster and faster" feeling is very cubic.

Again: in Machine Learning this exact function may be *unknown*. We only see points (side length, volume), and the algo tries to **learn this pattern from data**.

### Derivative (short and simple)

For $f(x) = ax^3 + bx^2 + cx + d$, the derivative is:

{% raw %}
$$
f'(x) = 3ax^2 + 2bx + c
$$
{% endraw %}

Why? Same idea again:

- $d$ is constant → derivative **0**
- derivative of $cx$ is **$c$**
- derivative of $x^2$ is **$2x$**, so $bx^2 \rightarrow 2bx$
- derivative of $x^3$ is **$3x^2$**, so $ax^3 \rightarrow 3ax^2$

For our box: $V(x) = x^3$, so

{% raw %}
$$
V'(x) = 3x^2
$$
{% endraw %}

That **$3x^2$** means: how fast the volume grows when you make the side a little longer.

- at $x = 1$: $V'(1) = 3$ → volume is growing at rate 3
- at $x = 2$: $V'(2) = 12$ → same tiny increase in side now grows volume much faster
- at $x = 3$: $V'(3) = 27$ → even faster

So unlike the linear case (constant slope), and a bit like quadratic, the cubic derivative **changes with $x$**. Here it stays positive (for $x \neq 0$), which matches the idea that volume only goes up as the side gets longer.

![Cube volume vs side length, cubic function and its derivative]({{ '/assets/images/functions/cubic_function.png' | relative_url }})

```python
# bring in numpy so we can make number arrays easily
import numpy as np
# bring in matplotlib so we can draw the graph
import matplotlib.pyplot as plt


# this is our cubic function: f(x) = a*x^3 + b*x^2 + c*x + d
def cubic(x, a=1, b=0, c=0, d=0):
    # cube x, multiply by a, then add the lower terms
    return a * x**3 + b * x**2 + c * x + d


# derivative of ax^3 + bx^2 + cx + d is 3*a*x^2 + 2*b*x + c
def derivative_cubic(x, a=1, b=0, c=0):
    # slope at each point (how fast f is changing)
    return 3 * a * x**2 + 2 * b * x + c


# cube box example: volume = x^3
a = 1   # cubic term
b = 0   # no x^2 term in this simple example
c = 0   # no x term in this simple example
d = 0   # volume is 0 when side is 0

# make 200 evenly spaced side lengths from 0 to 3.5
x = np.linspace(0, 3.5, 200)

# open a figure window with a comfortable size
plt.figure(figsize=(8, 5))

# draw the cubic volume curve as a blue line
plt.plot(x, cubic(x, a=a, b=b, c=c, d=d), label='V(x) = x^3', color='blue', linewidth=2)
# draw the derivative 3x^2 as a red dashed line
plt.plot(x, derivative_cubic(x, a=a, b=b, c=c), label="V'(x) = 3x^2", color='red', linestyle='--')

# mark three real points: side 1 -> 1, side 2 -> 8, side 3 -> 27
plt.scatter([1, 2, 3], [cubic(1, a, b, c, d), cubic(2, a, b, c, d), cubic(3, a, b, c, d)], color='blue', zorder=5)

# axhline draws a HORIZONTAL line; 0 here means y=0, so this line is the x-axis
plt.axhline(0, color='black', linewidth=0.5)
# axvline draws a VERTICAL line; 0 here means x=0, so this line is the y-axis
plt.axvline(0, color='black', linewidth=0.5)

# add a light grid so the graph is easier to read
plt.grid(True, linestyle='--', alpha=0.7)
# show the legend with our labels
plt.legend()
# give the plot a clear title
plt.title('Cube Volume vs Side Length (Cubic Function) and its derivative')
# label the x-axis
plt.xlabel('Side length x (meters)')
# label the y-axis
plt.ylabel('Volume V(x) (cubic meters)')
# tighten spacing so nothing gets cut off
plt.tight_layout()
# save the figure into images/ so we can use it later in the blog
plt.savefig('images/cubic_function.png', dpi=150, bbox_inches='tight')
# finally show the plot
plt.show()
```

## 4. Higher powers ($x^4$, $x^5$, ...)

If we keep moving to higher powers like $x^4$, $x^5$, $x^6$, and so on, the curve can **bend / wiggle more**. That means it can follow more complicated shapes than a straight line, a simple parabola, or even a cubic.

In math, a polynomial of degree $n$ can turn at most **$n - 1$** times:

- $x^2$ (degree 2) → at most **1** turn
- $x^3$ (degree 3) → at most **2** turns
- $x^4$ (degree 4) → at most **3** turns
- $x^5$ (degree 5) → at most **4** turns

So as the power goes up, the function gets more flexible and can make more turns. That is why $x^4$ can bend more than $x^3$, $x^5$ can bend more than $x^4$, and so on.

### Why this matters in Machine Learning

When working with real datasets, the hidden pattern is often **not** a straight line. Sometimes the data needs curves that go up, down, up again, and so on.

So one simple idea in ML is: try a function with higher powers, like:

{% raw %}
$$
f(x) = a_4 x^4 + a_3 x^3 + a_2 x^2 + a_1 x + a_0
$$
{% endraw %}

Those {% raw %}$a_4, a_3, \ldots${% endraw %} are the **coefficients** the model tries to learn from data. If the pattern is more complex, we may need higher powers ($x^4$, $x^5$, $x^6$, ...) so the function is flexible enough to approximate that pattern.

As datasets get bigger and problems get more complex, we generally need **more flexible functions**. Higher-degree polynomials are one easy way to see that idea.

One thing to keep in mind: if the power is *too* high, the curve can go wild and **overfit** (it memorizes training points instead of learning the real pattern). In modern Deep Learning we usually get that flexibility with neural nets instead of endlessly raising $x^{100}$. But the core lesson is the same: **complex patterns need flexible functions**, and learning those functions from data is what ML is about.

### Example: a degree-4 pattern a straight line cannot fit

Imagine some sensor / score that moves like this over time:

{% raw %}
$$
f(x) = 0.05x^4 - 0.8x^2 + 2
$$
{% endraw %}

This is degree **4**. It can go down, then up, then down again: a line ($ax+b$) cannot match that shape well. Below we plot it and its derivative.

Derivative (same rules as before):

{% raw %}
$$
f'(x) = 0.2x^3 - 1.6x
$$
{% endraw %}

(because $0.05x^4 \rightarrow 0.2x^3$, and $-0.8x^2 \rightarrow -1.6x$, and constant $2 \rightarrow 0$).

![Higher-degree pattern (degree 4) vs a too-simple line]({{ '/assets/images/functions/higher_degree_function.png' | relative_url }})

```python
# bring in numpy so we can make number arrays easily
import numpy as np
# bring in matplotlib so we can draw the graph
import matplotlib.pyplot as plt


# degree-4 example: f(x) = 0.05*x^4 - 0.8*x^2 + 2
def poly4(x):
    # higher power lets the curve wiggle more than a line or simple parabola
    return 0.05 * x**4 - 0.8 * x**2 + 2


# derivative: 0.2*x^3 - 1.6*x
def derivative_poly4(x):
    # slope changes a lot; that is why this shape can bend multiple times
    return 0.2 * x**3 - 1.6 * x


# make 300 evenly spaced x values from -4 to 4
x = np.linspace(-4, 4, 300)

# open a figure window with a comfortable size
plt.figure(figsize=(8, 5))

# draw the degree-4 curve as a blue line
plt.plot(x, poly4(x), label='f(x) = 0.05x^4 - 0.8x^2 + 2', color='blue', linewidth=2)
# draw a straight line for comparison (a linear pattern cannot match those bends)
plt.plot(x, 0*x + 2, label='a flat line (too simple)', color='green', linestyle=':', linewidth=2)
# draw the derivative as a red dashed line
plt.plot(x, derivative_poly4(x), label="f'(x) = 0.2x^3 - 1.6x", color='red', linestyle='--')

# mark a few points on the wiggly curve so the bends are easy to see
mark_x = np.array([-3, -1.5, 0, 1.5, 3])
plt.scatter(mark_x, poly4(mark_x), color='blue', zorder=5)

# axhline draws a HORIZONTAL line; 0 here means y=0, so this line is the x-axis
plt.axhline(0, color='black', linewidth=0.5)
# axvline draws a VERTICAL line; 0 here means x=0, so this line is the y-axis
plt.axvline(0, color='black', linewidth=0.5)

# add a light grid so the graph is easier to read
plt.grid(True, linestyle='--', alpha=0.7)
# show the legend with our labels
plt.legend()
# give the plot a clear title
plt.title('Higher-degree pattern (degree 4) vs a too-simple line')
# label the x-axis
plt.xlabel('x')
# label the y-axis
plt.ylabel('f(x)')
# tighten spacing so nothing gets cut off
plt.tight_layout()
# save the figure into images/ so we can use it later in the blog
plt.savefig('images/higher_degree_function.png', dpi=150, bbox_inches='tight')
# finally show the plot
plt.show()
```

In the next blog I am going to start with working with building actual ML models and there you will see the importance of these functions and how different ML algorithms help in predicting or approximating those functions.
