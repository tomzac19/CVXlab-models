"""User-defined operators for symbolic optimization problems.

This module allows you to define custom operators that extend the built-in 
operators available in cvxlab. Custom operators are automatically registered 
when this module is imported, ready to be used as symbolic operators in defining
symbolic problems.

Usage
-----
Simply define the custom operators as standard functions in this file. 
The operator can be used in defining symbolic problem expressions simply by
writing its name followed by parentheses containing the required arguments (defined 
as problems variables).

Function definition guidelines
------------------------------

1. Use clear, descriptive function names
2. Include comprehensive docstrings with Args, Returns, and Raises sections
3. Accept cvxpy Parameters, Constants, or Expressions as inputs
4. Return cvxpy Parameters, Constants, or Expressions as outputs
5. Include type hints for better code clarity
6. Validate input types and values with appropriate error handling
7. Use numpy for numerical computations on parameter values


Import required libraries
-------------------------
Make sure to import necessary libraries at the top of this file (already required
by cvxlab): numpy and cvxpy are commonly used, but you can import others as needed.

For more examples, refer to:
    cvxlab/support/util_operators.py


Example - 'power' operator
--------------------------

Example implementation::

    import numpy as np
    import cvxpy as cp

    def power(
            base: cp.Parameter | cp.Expression,
            exponent: cp.Parameter | cp.Expression,
    ) -> cp.Parameter:
        '''Calculate the element-wise power of a matrix or scalar.

        This funciton calculates the element-wise power of the base, provided an 
        exponent. Either base or exponent can be a scalar.

        Args:
            base (cp.Parameter | cp.Expression): The base for the power operation. 
                The corresponding value can be a scalar or a 1-D numpy array.
            exponent (cp.Parameter | cp.Expression): The exponent for the power 
                operation. The corresponding value can be a scalar or a 1-D numpy array.

        Returns:
            cp.Parameter: A new parameter with the same shape as the input parameters, 
                containing the result of the power operation.

        Raises:
            ValueError: If the base and exponent do not have the same shape and 
                neither is a scalar.
        '''
        if base.shape != exponent.shape:
            if base.is_scalar() or exponent.is_scalar():
                pass
            else:
                raise ValueError(
                    "Base and exponent must have the same shape. In case of "
                    "different shapes, one must be a scalar. "
                    f"Shapes -> base: {base.shape}, exponent: {exponent.shape}.")

        base_val: np.ndarray = base.value
        exponent_val: np.ndarray = exponent.value

        power = np.power(base_val, exponent_val)
        return cp.Parameter(shape=power.shape, value=power)
"""
import numpy as np
import cvxpy as cp


# Define your custom operators below
# -----------------------------------


def sum_df(
    modelled_years: cp.Parameter | cp.Constant | cp.Expression,
    tech_lifetime: cp.Parameter,
    discount_rate: cp.Parameter,
) -> cp.Parameter:
    """Compute sum of the discount factors for an array of investment years.

    For each year y in modelled_years, sums (1 + dr)**(-y) from k (investment year) to k + tech_lifetime - 1.
    This represents cumulative discount factors over a horizon.

    Args:
        modelled_years (cp.Parameter | cp.Constant | cp.Expression): Array of modelling years.
        tech_lifetime (cp.Parameter): Scalar horizon length.
        discount_rate (cp.Parameter): Scalar discount rate.

    Returns:
        cp.Parameter: Array of discounted sums, same length as modelled_years.

    Raises:
        TypeError: If inputs are not CVXPY Parameter/Constant.
        ValueError: If values are None, shapes are invalid, or inputs aren't numeric/scalar as expected.
    """
    # Type checks
    if not isinstance(modelled_years, (cp.Parameter, cp.Constant, cp.Expression)):
        raise TypeError("modelled_years must be a cvxpy Parameter or Constant.")
    if not isinstance(tech_lifetime, (cp.Parameter)) or \
       not isinstance(discount_rate, (cp.Parameter)):
        raise TypeError("tech_lifetime and discount_rate must be cvxpy Parameter.")

    # Extract values
    inv_y: np.ndarray = modelled_years.value
    lt: np.ndarray = tech_lifetime.value
    dr: np.ndarray = discount_rate.value

    # Value checks
    if inv_y is None or lt is None or dr is None:
        raise ValueError("Values assigned to modelled_years, tech_lifetime, and discount_rate cannot be None.")
    
    # Shape checks (assume inv_y is 1D vector, tech_lifetime and dr are scalars)
    if not len(dr) == 1:
        raise ValueError(
            f"Discount rate must be a scalar. Passed shape: '{dr.shape}'.")

    if not len(lt) == 1:
        raise ValueError(
            f"Lifetime must be a scalar. Passed dimension: '{len(lt)}'.")

    if not 1 in inv_y.shape:
        raise ValueError(
            f"Modelled years must be a vector. Passed dimension: '{inv_y.shape}'.")
        
    # If inv_y is a row vector, convert to column vector
    if inv_y.shape[1] != 1:
        inv_y = inv_y.T
    
    # Extract scalars
    dr = float(dr[0][0])
    lt = int(lt[0][0])
    period_length = inv_y.size

    # Summation of discount factors from the investment year k to the end of the lifetime
    SUM_DISC = np.zeros(period_length)
    SUM_DISC = np.expand_dims(SUM_DISC, axis=1)
    
    inv_y = inv_y.astype(int)
    for k_idx, k in enumerate(inv_y[:,0]):
        for y in range(k, k + lt):
            SUM_DISC[k_idx,0] += (1 + dr) ** (-y)

    # Return as CVXPY Parameter
    return cp.Parameter(shape=SUM_DISC.shape, value=SUM_DISC)