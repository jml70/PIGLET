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
        obj     (1,1) TwoPointTwoTimeCorrelation
        x       (3,:) double
    end
    P           = size(x, 2);
    
    %% iterate over particles p
    u_var       = zeros([3 P]);
    for p = 1 : P
        R_xx        = obj.covarianceTensor(x(:,p), x(:,p), 1, 1);
        u_var(:,p)  = diag(R_xx);
    end
end