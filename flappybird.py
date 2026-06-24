import neat
import pygame
from sys import exit
import random
import os  # <-- Add this at the top with your other imports

class Bird(pygame.Rect):
    def __init__(self, img, genome, net): # <-- Add genome and net parameters
        pygame.Rect.__init__(self, bird_x, bird_y, bird_width, bird_height)
        self.img = img
        self.velocity_y = 0 
        self.genome = genome # <-- Attach the genetic profile
        self.net = net       # <-- Attach the neural network

#game variables
GAME_WIDTH = 360
GAME_HEIGHT = 640

#bird class
bird_x = GAME_WIDTH/8
bird_y = GAME_HEIGHT/2
bird_width = 34 #17/12
bird_height = 24

#pipe class
pipe_x = GAME_WIDTH
pipe_y = 0
pipe_width = 64 #1/8
pipe_height = 512

class Pipe(pygame.Rect):
    def __init__(self, img):
        pygame.Rect.__init__(self, pipe_x, pipe_y, pipe_width, pipe_height)
        self.img = img
        self.passed = False

#game images
background_image = pygame.image.load("flappybirdbg.png")
bird_image = pygame.image.load("flappybird.png")
bird_image = pygame.transform.scale(bird_image, (bird_width, bird_height))
top_pipe_image = pygame.image.load("toppipe.png")
top_pipe_image = pygame.transform.scale(top_pipe_image, (pipe_width, pipe_height))
bottom_pipe_image = pygame.image.load("bottompipe.png")
bottom_pipe_image = pygame.transform.scale(bottom_pipe_image, (pipe_width, pipe_height))

#game logic
birds = []  # Create a list of 50 Bird instances
pipes = []
velocity_x = -2 #move pipes to the left speed (simulates bird moving right)
gravity = 0.4
score = 0
game_over = False

def draw():
    window.blit(background_image, (0, 0))
    
    # This is the only place "bird" should be mentioned now:
    for bird in birds:
        window.blit(bird.img, bird)

    for pipe in pipes:
        window.blit(pipe.img, pipe)
    
    text_str = str(int(score))
    if game_over:
        text_str = "Game Over: " + text_str

    text_font = pygame.font.SysFont("Comic Sans MS", 45)
    text_render = text_font.render(text_str, True, "white")
    window.blit(text_render, (5, 0))

def move():
    global score
    
    # 1. Move the pipes left
    for pipe in pipes:
        pipe.x += velocity_x

    # 2. Move birds and check for deaths
    # We loop backwards using range() so we can safely delete birds
    for i in range(len(birds) - 1, -1, -1):
        bird = birds[i]
        
        # Apply gravity using the bird's personal velocity
        bird.velocity_y += gravity
        bird.y += bird.velocity_y
        
        # Death Condition 1: Falling off the bottom OR hitting the ceiling
        if bird.y > GAME_HEIGHT or bird.y <= 0:
            bird.genome.fitness -= 2  
            birds.pop(i)
            continue
            
        # Death Condition 2 & Score: Checking the pipes
        hit_pipe = False
        for pipe in pipes:
            # Score tracking (only triggers once per pipe pair)
            if not pipe.passed and bird.x > pipe.x + pipe.width:
                score += 0.5 
                pipe.passed = True
                
            # Collision detection
            if bird.colliderect(pipe):
                hit_pipe = True
                break # Stop checking other pipes if it already crashed
                
        if hit_pipe:
            birds.pop(i) # Remove the dead bird

    # 3. Clean up pipes that moved off the left side
    while len(pipes) > 0 and pipes[0].x < -pipe_width:
        pipes.pop(0)

def create_pipes():
    random_pipe_y = pipe_y - pipe_height/4 - random.random()*(pipe_height/2) #0-h/2
    opening_space = GAME_HEIGHT/4

    top_pipe = Pipe(top_pipe_image)
    top_pipe.y = random_pipe_y
    pipes.append(top_pipe)

    bottom_pipe = Pipe(bottom_pipe_image)
    bottom_pipe.y = top_pipe.y + top_pipe.height + opening_space
    pipes.append(bottom_pipe)

    print(len(pipes))

pygame.init() #always needed to initialize pygame
window = pygame.display.set_mode((GAME_WIDTH, GAME_HEIGHT))
pygame.display.set_caption("Flappy Bird")
clock = pygame.time.Clock()

create_pipes_timer = pygame.USEREVENT + 0
pygame.time.set_timer(create_pipes_timer, 1500) #marks every 1.5 seconds

def eval_genomes(genomes, config):
    global score, pipes, birds
    
    score = 0
    pipes.clear()
    birds.clear()
    
    # Spawn a population of birds with their own unique neural networks
    for genome_id, genome in genomes:
        genome.fitness = 0  # Start with 0 fitness
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        birds.append(Bird(bird_image, genome, net))
        
    run = True
    while run and len(birds) > 0:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False
                pygame.quit()
                exit()
            
            if event.type == create_pipes_timer:
                create_pipes()
        
        # 1. Fix the Target: Look for the NEXT pair of pipes
        pipe_idx = 0
        # If we passed the first top pipe, target the next top pipe (index 2)
        if len(pipes) > 1 and birds[0].x > pipes[0].x + pipes[0].width:
            pipe_idx = 2 
        
        # 2. Ask every bird's brain what to do
        for bird in birds:
            bird.genome.fitness += 0.1 
            
            # Make sure the pipe we are targeting has actually spawned
            if pipe_idx < len(pipes):
                top_pipe = pipes[pipe_idx]
                
                # Input 2: Distance to the pipe
                dist_x = abs(bird.x - top_pipe.x)
                
                # Input 3: The exact Y coordinate of the GAP (bottom of the top pipe)
                gap_y = top_pipe.y + top_pipe.height
                dist_y = abs(bird.y - gap_y)
                
                # Feed the accurate data to the brain
                output = bird.net.activate((bird.y, dist_x, dist_y))
                
                if output[0] > 0.5:
                    bird.velocity_y = -6
                    
        move()
        draw()
        pygame.display.update()
        clock.tick(60)

# ----------------------------------------------------
# NEAT Initialization
# ----------------------------------------------------
def run_neat(config_path):
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation,
                         config_path)

    # Create the population and set up the console reporters
    p = neat.Population(config)
    p.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    p.add_reporter(stats)

    # Run the simulation for up to 50 generations
    winner = p.run(eval_genomes, 50)

if __name__ == "__main__":
    local_dir = os.path.dirname(__file__)
    config_path = os.path.join(local_dir, "config-feedforward.txt")
    run_neat(config_path)