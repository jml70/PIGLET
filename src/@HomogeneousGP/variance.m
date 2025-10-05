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
        obj     (1,1) HomogeneousGP
        x       (3,:) double
    end
    P           = size(x, 2);

    u_var       = [obj.R00(1,1); obj.R00(2,2); obj.R00(3,3)] * ones(1,P); % 3 x P
end
