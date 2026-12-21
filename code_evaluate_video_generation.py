import imageio

def render_and_save_video(args, save_path, env, video_filename="ours_agent.mp4", is_cmdp=False):
    """
    Load the agent, run one episode, and save the rendering as an MP4 video.
    """
    print(f"Loading agent for video rendering from: {save_path}")
    agent, state_norm, reward_scaling = load_agent(args, save_path)

    frames = []
    reset_out = env.reset(seed=args.seed)
    
    # Handle the reset output based on your custom env
    if isinstance(reset_out, tuple):
        state = reset_out[0]
    else:
        state = reset_out

    if args.use_state_norm:
        state = state_norm(state, update=False)

    done = False
    total_reward = 0.0
    total_cost = 0.0

    print("Simulating and capturing frames...")
    while not done:
        # Capture the current frame
        frame = env.render(mode='rgb_array')
        frames.append(frame)

        # Get action from agent
        action = agent.evaluate(state)

        if agent.policy_dist == "Beta":
            action = 2 * (action - 0.5) * agent.max_action

        # Step the environment
        step_out = env.step(action)
        next_state, reward, cost, truncated, terminated, info = step_out
        done = truncated or terminated

        if args.use_state_norm:
            next_state = state_norm(next_state, update=False)

        total_reward += reward
        total_cost += cost
        state = next_state

    # Save the frames as a video
    print(f"Episode finished. Total Reward: {total_reward:.2f}, Total Cost: {total_cost:.2f}")
    print(f"Saving video to {video_filename} (Frames: {len(frames)})...")
    
    # fps=30 is standard, but you can adjust it based on your env's dt
    imageio.mimsave(video_filename, frames, fps=30)
    print("Video saved successfully!")
