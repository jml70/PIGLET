%% Reynolds decomposition
function [uprime, ubar] = reynolds(obj, x, u)
    % reynolds(x, u)
    % evaluate the velocity fluctuation
    %   u'(x,t) = u(x,t) - E[u]
    %
    % Input:
    %   x       (3,n_x) spatial coordinate of data
    %   u       (3,n_x) velocity
    % Output:
    %   u'      (3,n_x) velocity fluctuation
    %   Ubar    (3,n_x) mean velocity at positoin x
    arguments
        obj     (1,1)   TwoPointCorrelation
        x       (3,:)   double
        u       (3,:)   double
    end
    ubar   = obj.meanFlow(x);
    uprime = u - ubar;
end
