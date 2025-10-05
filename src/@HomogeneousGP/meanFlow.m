function U_mean = meanFlow(obj, x)
    % meanFlow(x)
    % 
    % Evaluate the mean flow at given points
    %
    % Input:
    %   x       (3,P)   3D spatial coordinates of P points 
    % Output:
    %   U_mean  (3,P)   mean velocity at each x
    arguments
        obj     (1,1) HomogeneousGP
        x       (3,:) double
    end
    P           = size(x, 2);
    
    %% use NUFFT to evaluate at query points
    U_mean      = obj.designMatrixProduct(obj.meanWeights, x); % (3,P)
end