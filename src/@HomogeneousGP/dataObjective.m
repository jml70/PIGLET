function [f,grad] = dataObjective(obj, pos, vel, realWeights)
    % [f, grad] = dataObjective(obj, pos, vel, weights)
    % 
    % computes the negative log-likelihood of the data (pos,vel)
    % given the Gaussian prior on the weights and noise described by the
    % model
    % 
    % Input:
    %   pos     (3,P)       position of input data
    %   vel     (3,P)       noisy observations
    %   weights (N,1)       normalised weight vector, in real-valued and flattened format
    % Output:
    %   f       (1,1)       negative log likelihood of these weights given the data
    %   grad    (N,1)       gradient in negative log likelihood
    arguments
        obj             (1,1) ChannelGP
        pos             (3,:) double
        vel             (3,:) double
        realWeights     (:,1) double
    end
    
    error('not implemented yet');