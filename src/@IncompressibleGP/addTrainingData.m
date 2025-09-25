function obj = addTrainingData(obj, pos, vel)
    % addTrainingData
    % IncompressibleGP implementation of addTrainingData
    %
    % adds observations for the training of model hyperparameters
    %
    % Input:
    %   pos     (3,N) spatial coordinates of N points
    %   vel     (3,N) velocity sampled at each of N points

    arguments
        obj     (1,1)   IncompressibleGP
        pos     (3,:)   double
        vel     (3,:)   double
    end
    % Add training data (X, V): both are 3 x N matrices
    obj.dataX{end+1} = pos;
    obj.dataV{end+1} = vel;
end