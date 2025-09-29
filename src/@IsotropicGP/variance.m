function u_var = variance(obj, x)
    % variance(x)
    % 
    % Evaluate the single-point variance R(x, x) 
    %
    % Input:
    %   x       (3,P)   3D spatial coordinates of P points 
    % Output:
    %   R       (3,P)   variance of velocity at each x
    arguments
        obj     (1,1) IsotropicGP
        x       (3,:) double
    end
    P           = size(x, 2);       
    u_var       = ones(3,P) * sum(obj.theta_U); % all kernels are defined such that KLL(0)=1 and KNN(0)=1
end